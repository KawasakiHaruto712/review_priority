"""確認用の窓長（長い固定日数と、リリース期間に対する割合）を、版ごとの日数に直す（design.md §20。2027-01-01）。

割合の分母は、評価する版の 1 つ前のリリース期間の長さ N_prev。今回の長さは延期などで変わりうるので使わない。
"""
from __future__ import annotations

import math

import pandas as pd

from src.common.data_loader import _drop_release_anomalies
from analysis.preliminary.lookback_window import constants, window_sweep


def prev_cycle_days(rel_df: pd.DataFrame, project: str, version: str) -> int:
    """評価する版の 1 つ前のリリース期間の長さ（日）。1 つ前の版の公開日 − 2 つ前の版の公開日。"""
    cs_R, _ce_R = window_sweep.release_cycle(rel_df, project, version)
    pdf = _drop_release_anomalies(rel_df[rel_df["project"] == project])
    earlier = [d for d in pd.to_datetime(pdf["release_date"]) if d < pd.Timestamp(cs_R)]
    if not earlier:
        raise ValueError(f"2 つ前のリリースが見つかりません: {project} {version}")
    return (pd.Timestamp(cs_R) - max(earlier)).days


def ratio_to_days(prev_days: int, percent: float) -> int:
    """割合（%）を日数に直す。四捨五入し、1 日未満は 1 日にする（§20.3）。"""
    return max(1, math.floor(prev_days * percent / 100 + 0.5))


def extra_windows(prev_days: int) -> dict[str, int]:
    """確認用の 12 通りの {名前: 日数}（固定日数 3・割合 9。§20.2）。"""
    out = dict(constants.EXTRA_FIXED_DAYS)
    out.update({name: ratio_to_days(prev_days, p) for name, p in constants.EXTRA_RATIO_PERCENT.items()})
    return out
