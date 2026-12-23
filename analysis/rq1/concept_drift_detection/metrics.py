"""評価指標（design.md §8.1）。lookback_window と同一の一式（B2＝本ディレクトリに複製）。

- compute_day_metrics      : 1 評価日（1 スナップショット）の全指標
- compute_day_metrics_many : 同じ評価日を多くの probe（ずれ d ごと）で予測したときの全指標をまとめて出す。
                             値は 1 本ずつ compute_day_metrics を呼ぶのと同じ（2026-12-22。日単位の精度表は評価が数百万回になるため）
- metric_columns           : 指標カラム名の一覧

指標：AUC / precision・recall・f1(0.5) / precision@k・recall@k・f1@k / MAP / 正規化順位 / MRR /
plug-in の precision・recall・f1（＋k・しきい値。2026-10-22。pretrained_encoders/design.md §15.4）。
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

NAN = float("nan")


def _topk(y_sorted: np.ndarray, k: int, n_pos: int) -> tuple[float, float, float]:
    """スコア降順に並べた y_sorted の上位 k での precision/recall/f1。"""
    n = len(y_sorted)
    if k is None or k <= 0 or n_pos <= 0:
        return NAN, NAN, NAN
    kk = min(k, n)
    hits = float(y_sorted[:kk].sum())
    prec = hits / kk
    rec = hits / n_pos
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return prec, rec, f1


def _plugin(y_sorted: np.ndarray, p_sorted: np.ndarray, n_pos: int) -> dict:
    """plug-in の判定（pretrained_encoders/design.md §15.4。2026-10-22。lookback_window と同じもの）。

    確率の大きい順に並べ、2 × 上位 k 件の確率の和 ÷ (k ＋ 全件の確率の和) が最大の k（k ≥ 1）を選び、上位 k 件を正例と判定する
    （F1 の期待値の近似。Lewis 1995 式 (17)、Dembczyński ら 2017 §4.1）。正解ラベルは k を選ぶのに使わない。
    """
    n = len(p_sorted)
    if n == 0:
        return {k: NAN for k in PLUGIN_COLUMNS}
    s = np.cumsum(p_sorted)
    g = 2.0 * s / (np.arange(1, n + 1) + s[-1])
    k = int(np.argmax(g)) + 1
    hits = float(y_sorted[:k].sum())
    return {"precision_plugin": hits / k,
            "recall_plugin": hits / n_pos if n_pos > 0 else NAN,
            "f1_plugin": 2.0 * hits / (k + n_pos) if (k + n_pos) > 0 else NAN,
            "k_plugin": float(k),
            "thr_plugin": float(p_sorted[k - 1])}


PLUGIN_COLUMNS = ["precision_plugin", "recall_plugin", "f1_plugin", "k_plugin", "thr_plugin"]


def compute_day_metrics(y_true, score, k_list, threshold: float = 0.5) -> dict:
    """1 評価日の全指標を {指標名: 値} で返す。計算不能は NaN。"""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(score, dtype=float)
    n = len(yt)
    n_pos = int(yt.sum())
    n_neg = n - n_pos
    both = n_pos > 0 and n_neg > 0
    yhat = (yp >= threshold).astype(int)

    out: dict[str, float] = {}
    out["auc"] = float(roc_auc_score(yt, yp)) if both else NAN
    out["map"] = float(average_precision_score(yt, yp)) if n_pos > 0 else NAN
    out["precision"] = float(precision_score(yt, yhat, zero_division=0))
    out["recall"] = float(recall_score(yt, yhat, zero_division=0))
    out["f1"] = float(f1_score(yt, yhat, zero_division=0))

    order = np.argsort(-yp, kind="stable")
    y_sorted = yt[order]
    for k, label in [(k, str(k)) for k in k_list] + [(n_pos, "pos")]:
        prec, rec, f1 = _topk(y_sorted, k, n_pos)
        out[f"precision@{label}"] = prec
        out[f"recall@{label}"] = rec
        out[f"f1@{label}"] = f1
    out.update(_plugin(y_sorted, yp[order], n_pos))     # plug-in の F1（2026-10-22）

    if n_pos > 0 and n > 1:
        ranks = np.empty(n, dtype=int)
        ranks[order] = np.arange(n)          # 0-indexed rank（0=最上位）
        pos_ranks = ranks[yt == 1]
        out["norm_rank"] = float(np.mean(pos_ranks / (n - 1)))
        out["mrr"] = float(np.max(1.0 / (pos_ranks + 1)))
    else:
        out["norm_rank"] = NAN
        out["mrr"] = NAN
    return out


def metric_columns(k_list) -> list[str]:
    """指標カラム名の一覧（固定順）。"""
    cols = ["auc", "map", "precision", "recall", "f1"]
    for label in [str(k) for k in k_list] + ["pos"]:
        cols += [f"precision@{label}", f"recall@{label}", f"f1@{label}"]
    cols += ["norm_rank", "mrr"]
    cols += PLUGIN_COLUMNS                              # plug-in の F1（2026-10-22。後ろに足し、今までの列の並びは変えない）
    return cols


def compute_day_metrics_many(y_true, scores: np.ndarray, k_list, threshold: float = 0.5) -> np.ndarray:
    """1 評価日の全指標を、予測の列ごとにまとめて出す（列の並びは metric_columns(k_list)）。

    scores は (Change の数 n, 予測の数 m)。返り値は (m, 指標の数)。両クラスがそろった日だけに使う（MIN 床の確かめの後）。
    同点の扱いは compute_day_metrics と同じ：AUC・MAP は同点をひとまとめに、上位 k・順位は元の並びの順（安定な並べ替え）。
    """
    yt = np.asarray(y_true, dtype=float)
    S = np.asarray(scores, dtype=float)
    n, m = S.shape
    n_pos = int(yt.sum())
    n_neg = n - n_pos
    if n_pos < 1 or n_neg < 1:
        raise ValueError("正例と負例がそろっていない日です")
    out: dict[str, np.ndarray] = {}

    order = np.argsort(-S, axis=0, kind="stable")               # 列ごとに確率の大きい順
    p = np.take_along_axis(S, order, axis=0)
    y = yt[order]
    tp = np.cumsum(y, axis=0)                                    # 上位 i+1 件の中の正例の数
    rank = np.arange(1, n + 1, dtype=float)[:, None]

    # 同点のかたまりの終わり・始まりの位置（1 始まりの件数）
    is_end = np.ones((n, m), dtype=bool)
    is_end[:-1] = p[:-1] != p[1:]
    end = np.where(is_end, rank, np.inf)
    end = np.minimum.accumulate(end[::-1], axis=0)[::-1]
    is_start = np.ones((n, m), dtype=bool)
    is_start[1:] = is_end[:-1]
    start = np.maximum.accumulate(np.where(is_start, rank, 0.0), axis=0)

    # AUC：小さい方からの順位（同点は平均順位）の正例の和（Mann–Whitney）
    asc_rank = n + 1 - (start + end) / 2.0
    out["auc"] = ((asc_rank * y).sum(axis=0) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    # MAP：正例ごとに、そのかたまりの終わりまでの適合率を足して正例の数で割る
    tp_end = np.take_along_axis(tp, end.astype(int) - 1, axis=0)
    out["map"] = (tp_end / end * y).sum(axis=0) / n_pos

    # しきい値 0.5
    n_hat = (S >= threshold).sum(axis=0).astype(float)
    hit = ((S >= threshold) * yt[:, None]).sum(axis=0)
    out["precision"] = np.divide(hit, n_hat, out=np.zeros(m), where=n_hat > 0)
    out["recall"] = hit / n_pos
    out["f1"] = 2.0 * hit / (n_hat + n_pos)

    for k, label in [(k, str(k)) for k in k_list] + [(n_pos, "pos")]:
        kk = min(k, n)
        h = tp[kk - 1]
        prec, rec = h / kk, h / n_pos
        out[f"precision@{label}"], out[f"recall@{label}"] = prec, rec
        out[f"f1@{label}"] = np.divide(2 * prec * rec, prec + rec, out=np.zeros(m), where=(prec + rec) > 0)

    # plug-in（_plugin と同じ式）
    s = np.cumsum(p, axis=0)
    k_idx = np.argmax(2.0 * s / (rank + s[-1]), axis=0)
    cols = np.arange(m)
    h, k = tp[k_idx, cols], k_idx + 1.0
    out["precision_plugin"], out["recall_plugin"] = h / k, h / n_pos
    out["f1_plugin"] = 2.0 * h / (k + n_pos)
    out["k_plugin"], out["thr_plugin"] = k, p[k_idx, cols]

    out["norm_rank"] = ((rank - 1) / (n - 1) * y).sum(axis=0) / n_pos
    out["mrr"] = 1.0 / (np.argmax(y > 0, axis=0) + 1.0)
    return np.stack([out[c] for c in metric_columns(k_list)], axis=1)
