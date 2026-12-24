"""正例とする線の引き方（design.md §9.5）。

指標の計算（release.py）と見返し用の表（review.py）で、同じ関数を使う。同じ点数の Change が並んだときの扱いも、
lookback_window/metrics.py と同じ（行の並びを保つ安定な並べ替え）。
"""
from __future__ import annotations

import numpy as np

from analysis.preliminary.lookback_window import metrics as M
from analysis.preliminary.lookback_window import constants as LW

THRESHOLD = "threshold_0.5"     # 確率 0.5 以上
PLUGIN = "plugin"               # plug-in（F1 の期待値の近似が最大になる件数）
TOP_K = "top_k"                 # その日の点数の上位 K 件
LABEL = "label"                 # モデル自身の判定（1／0）

RULE_OF_MODEL = {"brf": THRESHOLD, "rf": THRESHOLD, "xgboost": THRESHOLD, "lightgbm": THRESHOLD,
                 "gpp": TOP_K, "multicr": LABEL}
RULE_COLUMNS = ["precision_rule", "recall_rule", "f1_rule", "k_rule"]


def order_of(score: np.ndarray) -> np.ndarray:
    """点数の大きい順の並び（同じ点数は行の並びのまま）。"""
    return np.argsort(-np.asarray(score, dtype=float), kind="stable")


def judge(rule: str, score, k: int | None = None) -> np.ndarray:
    """1 日分の出力を、正例（True）と負例（False）に分ける。"""
    s = np.asarray(score, dtype=float)
    if rule == THRESHOLD:
        return s >= LW.CLASSIFY_THRESHOLD
    if rule == LABEL:
        return s == 1.0
    order = order_of(s)
    if rule == PLUGIN:
        k = int(M._plugin(np.zeros(len(s)), s[order], 0)["k_plugin"]) if len(s) else 0   # 件数の決め方に正解は使わない
    elif rule == TOP_K:
        if k is None:
            raise ValueError("上位 K 件の判定には K が要ります")
        k = min(int(k), len(s))                          # Change が K 件より少なければ全部を正例にする
    else:
        raise ValueError(f"知らない線の引き方です：{rule}")
    out = np.zeros(len(s), dtype=bool)
    out[order[:k]] = True
    return out


def scores_of(y_true, positive: np.ndarray) -> dict[str, float]:
    """判定から precision・recall・F1 と、正例とした件数。"""
    y = np.asarray(y_true, dtype=float) == 1.0
    hits, k, n_pos = int((y & positive).sum()), int(positive.sum()), int(y.sum())
    return {"precision_rule": hits / k if k else 0.0,
            "recall_rule": hits / n_pos if n_pos else 0.0,
            "f1_rule": 2.0 * hits / (k + n_pos) if (k + n_pos) else 0.0,
            "k_rule": float(k)}


def blank_meaningless(model: str, mvals: dict) -> dict:
    """意味のない指標を空にする（§9.8）：gpp は 0.5 と plug-in、multicr は確率か順位が要るもの。"""
    if model == "gpp":
        drop = {"precision", "recall", "f1", *M.PLUGIN_COLUMNS}
    elif model == "multicr":
        drop = set(M.metric_columns(LW.K_LIST)) - {"precision", "recall", "f1"}
    else:
        return mvals
    return {c: (M.NAN if c in drop else v) for c, v in mvals.items()}
