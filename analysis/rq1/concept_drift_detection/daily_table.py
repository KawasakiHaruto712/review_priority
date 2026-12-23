"""評価日 × 時期のずれ d（日）の精度を計算する（日次スライド学習。design.md §17.3〜§17.5）。

各 seed k（＝その版の事前学習エンコーダ。版ごと。§17.2）について：
  1. 凍結エンコーダで**全日の集合を 1 回だけ埋め込みキャッシュ**
  2. 評価日 X・ずれ d の学習の窓 ＝ [X − 1 − d − W ＋ 1, X − 1 − d] で linear probe を貼り直す。
     probe は「窓の終わりの日」で使い回す（本数は約 L_v ＋ D_v。§17.7）
  3. その評価日を Δ=1 で予測 → 日次の指標。1 評価日の全部のずれをまとめて計算する（値は 1 本ずつのときと同じ）
  4. 汎用ヘッドも各評価日で評価（ずれによらない）
マス (X, d) の値 ＝ 5 seed の中央値（日で平均しない）。d ＝ 0 が窓長の調査の窓そのもの。
"""
from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import torch

from analysis.rq1.concept_drift_detection import constants, metrics
from analysis.rq1.concept_drift_detection.probe_store import head_to_vector
from src.common import settings as pre
from src.model import set_transformer as st

logger = logging.getLogger(__name__)

# 欠けた理由（daily_metrics の missing_reason）。番号で持ち、書くときに言葉へ直す
REASONS = ("", "no_eval_data", "eval_guard", "train_guard")
OK, NO_EVAL_DATA, EVAL_GUARD, TRAIN_GUARD = range(4)


@dataclass
class DailyResult:
    """1 版ぶんの結果。軸は seed・評価日（古い順）・ずれ d（0 〜 D_v − 1）・指標。値の欠けは NaN。"""
    metric_names: list[str]
    seeds: list[int]                # seed の番号
    eval_days: list                 # 評価日（date）。[cs, ce − 1] の全部の日（集合のない日も入る）
    probe: np.ndarray               # (seed, 評価日, ずれ, 指標)
    general: np.ndarray             # (seed, 評価日, 指標)
    reason: np.ndarray              # (seed, 評価日, ずれ)
    general_reason: np.ndarray      # (評価日,)
    n_pos_eval: np.ndarray          # (評価日,)
    n_neg_eval: np.ndarray
    n_pos_train: np.ndarray         # (評価日, ずれ)
    n_neg_train: np.ndarray

    @property
    def depth(self) -> int:
        return self.probe.shape[2]

    def median(self) -> np.ndarray:
        """マスの値 (評価日, ずれ, 指標)：欠けていない seed の中央値。全 seed が欠けたら NaN（§17.5）。"""
        agg = np.nanmedian if constants.REPEAT_AGG == "median" else np.nanmean
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)       # 全部 NaN のマス
            return agg(self.probe, axis=0)


@torch.no_grad()
def predict_many(emb: np.ndarray, weights: np.ndarray, device) -> np.ndarray:
    """1 評価日の埋め込み (n, d_model) に、多くの線形ヘッド (m, d_model＋1) をまとめて当てた確率 (n, m)。"""
    x = torch.from_numpy(np.asarray(emb, dtype=np.float32)).to(device)
    w = torch.from_numpy(np.asarray(weights, dtype=np.float32)).to(device)
    return torch.sigmoid(x @ w[:, :-1].T + w[:, -1]).cpu().numpy()


def build_daily(day_sets: dict, eval_days: list, *, encoders, scaler, window_days: int, depth: int,
                seeds: list[int] | None = None, base_seed: int | None = None, device=None, probe_sink=None) -> DailyResult:
    """1 版の全評価日 × 全部のずれを計算する。

    day_sets   : {日付 -> TSet}（学習に遡る範囲＋評価期間。1 日 1 集合）
    eval_days  : 評価日（binning.evaluation_days）
    encoders   : [(凍結エンコーダ, 汎用ヘッド), ...]（その版の締めのもの。seed ごと）
    seeds      : encoders の並びに対応する seed の番号（省くと 0 から）。probe の学習の seed は base_seed ＋ 番号
    window_days: 学習の窓の長さ W（日）／ depth: ずれの数 D_v
    probe_sink : probe を学習するたびに probe_sink(seed_idx, 窓の終わりの日, head) を呼ぶ（寄与度の分析用の保存）
    """
    names = metrics.metric_columns(constants.K_LIST)
    base_seed = constants.RANDOM_SEED if base_seed is None else base_seed
    device = st.resolve_device() if device is None else device
    seeds = list(range(len(encoders))) if seeds is None else list(seeds)
    all_dates = sorted(day_sets)
    S, E, M = len(encoders), len(eval_days), len(names)

    res = DailyResult(names, seeds, list(eval_days), np.full((S, E, depth, M), np.nan), np.full((S, E, M), np.nan),
                      np.zeros((S, E, depth), np.int8), np.zeros(E, np.int8),
                      np.zeros(E, np.int64), np.zeros(E, np.int64),
                      np.zeros((E, depth), np.int64), np.zeros((E, depth), np.int64))

    # 評価日の側の確かめ（seed によらない）
    labels = {}
    for i, x in enumerate(eval_days):
        s = day_sets.get(x)
        if s is None or len(s) == 0:
            res.general_reason[i] = NO_EVAL_DATA
            continue
        yt = np.array(s.labels, dtype=float)
        labels[i] = yt
        res.n_pos_eval[i], res.n_neg_eval[i] = int(yt.sum()), int(len(yt) - yt.sum())
        if res.n_pos_eval[i] < 1 or res.n_neg_eval[i] < 1 or len(yt) < constants.MIN_EVAL:
            res.general_reason[i] = EVAL_GUARD
    res.reason[:] = res.general_reason[None, :, None]

    # 窓の終わりの日ごとの学習データ（seed によらない）
    ends = sorted({x - timedelta(days=1 + d) for x in eval_days for d in range(depth)})
    end_index = {e: j for j, e in enumerate(ends)}
    train_dates, n_pos_t, n_neg_t = [], np.zeros(len(ends), np.int64), np.zeros(len(ends), np.int64)
    for j, e in enumerate(ends):
        dates = [e - timedelta(days=b) for b in range(window_days - 1, -1, -1)]
        dates = [d for d in dates if d in day_sets]
        train_dates.append(dates)
        total = sum(len(day_sets[d]) for d in dates)
        n_pos_t[j] = int(sum(sum(day_sets[d].labels) for d in dates))
        n_neg_t[j] = total - n_pos_t[j]
    trainable = (n_pos_t >= 1) & (n_neg_t >= 1) & (n_pos_t + n_neg_t >= constants.MIN_TRAIN)
    col = np.array([[end_index[x - timedelta(days=1 + d)] for d in range(depth)] for x in eval_days]).reshape(E, depth)
    res.n_pos_train[:], res.n_neg_train[:] = n_pos_t[col], n_neg_t[col]

    for k, (encoder, general_head) in enumerate(encoders):
        seed = base_seed + seeds[k]
        embeds = st.embed_sets(encoder, scaler, [day_sets[d] for d in all_dates], device)
        emb_by_date = dict(zip(all_dates, embeds))

        # 窓の終わりの日ごとに probe を 1 本ずつ学習する
        weights = np.zeros((len(ends), pre.D_MODEL + 1), np.float32)
        have = np.zeros(len(ends), bool)
        for j in np.flatnonzero(trainable):
            dates = train_dates[j]
            head = st.train_probe([emb_by_date[d] for d in dates], [day_sets[d] for d in dates], seed, device)
            if head is None:
                continue
            weights[j], have[j] = head_to_vector(head), True
            if probe_sink is not None:
                probe_sink(seeds[k], ends[j], head)

        general_w = head_to_vector(general_head)[None, :]
        for i, yt in labels.items():
            if res.general_reason[i] != OK:
                continue
            emb = emb_by_date[eval_days[i]]
            res.general[k, i] = metrics.compute_day_metrics_many(
                yt, predict_many(emb, general_w, device), constants.K_LIST, constants.CLASSIFY_THRESHOLD)[0]
            ok = have[col[i]]
            res.reason[k, i, ~ok] = TRAIN_GUARD
            if ok.any():
                prob = predict_many(emb, weights[col[i][ok]], device)
                res.probe[k, i, ok] = metrics.compute_day_metrics_many(
                    yt, prob, constants.K_LIST, constants.CLASSIFY_THRESHOLD)
        logger.info(f"seed{seeds[k]}：probe {int(have.sum())} 本・評価日 {len(labels)} 日 × ずれ {depth}")
    return res
