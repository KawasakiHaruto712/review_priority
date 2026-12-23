"""評価日ごとの F1 値 → 1 位の N と上がり幅（design.md §12.3・§12.4 の 1）。"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from analysis.rq2.release_best_size import constants

SEP = "|"       # 同着のとき、1 位（最下位）の N を並べる区切り


def daily_values(metrics: pd.DataFrame) -> pd.DataFrame:
    """評価日（行）× N（列）の F1 値（5 seed の中央値。欠けた seed・NaN を除く）。値のないところは NaN。"""
    d = metrics[(metrics["missing"] == 0) & metrics["value"].notna()]
    t = d.pivot_table(index="day", columns="size", values="value", aggfunc="median")
    return t.reindex(columns=list(constants.SIZES)).sort_index()


def _names(hit: np.ndarray) -> str:
    return SEP.join(s for s, h in zip(constants.SIZES, hit) if h)


def version_rows(project: str, version: str, metrics: pd.DataFrame, cs: date, ce: date, selected: str) -> pd.DataFrame:
    """1 版の評価日 [cs, ce − 1] の全部の日の行。6 通りの N がそろわない日は complete ＝ 0 で、1 位などは空。"""
    days = [d.date() for d in pd.date_range(cs, ce, inclusive="left")]
    values = daily_values(metrics)
    values.index = [date.fromisoformat(str(d)[:10]) for d in values.index]
    v = values.reindex(days).to_numpy(dtype=float)
    complete = ~np.isnan(v).any(axis=1)
    rows = pd.DataFrame({"project": project, "version": version, "day": [d.isoformat() for d in days],
                         "u": np.arange(len(days)) / len(days), "complete": complete.astype(int)})
    for j, s in enumerate(constants.SIZES):
        rows[f"value_{s}"] = v[:, j]
    first, last = [""] * len(days), [""] * len(days)
    best = np.full(len(days), np.nan)
    for i in np.flatnonzero(complete):
        best[i] = v[i].max()
        first[i], last[i] = _names(v[i] == v[i].max()), _names(v[i] == v[i].min())
    rows["first"], rows["last"], rows["best_value"], rows["selected"] = first, last, best, selected
    rows["gain"] = best - v[:, constants.SIZES.index(selected)]
    return rows


def winners(rows: pd.DataFrame, column: str = "first") -> np.ndarray:
    """6 通りがそろう日（古い順）× N の 0・1（同着は両方 1）。"""
    names = rows.loc[rows["complete"] == 1, column]
    return np.array([[float(s in set(x.split(SEP))) for s in constants.SIZES] for x in names]).reshape(-1, len(constants.SIZES))
