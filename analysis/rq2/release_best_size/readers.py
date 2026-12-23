"""窓長の調査の出力とリリースの日を読む（design.md §12.2）。読むだけで、書き込みはしない。"""
from __future__ import annotations

import json
from datetime import date

import pandas as pd

from analysis.rq2.release_best_size import constants
from src.common.data_loader import get_release_cycle


def versions(project: str) -> list[str]:
    """その project の評価する版（古い順）。要約表の列（版・版_std・Ave・Ave_std）から版だけを取る。"""
    cols = pd.read_csv(constants.summary_path(project), index_col=0).columns
    return [c for c in cols if not c.endswith("_std") and c != "Ave"]


def size_metrics(project: str, version: str) -> pd.DataFrame:
    """metrics.csv → 列 day・size・seed・missing・value（F1 値）。汎用ヘッド（general）の行は除く。"""
    d = pd.read_csv(constants.metrics_path(project, version),
                    usecols=["day", "window", "seed", "missing", constants.METRIC])
    d = d.rename(columns={"window": "size", constants.METRIC: "value"})
    d = d[d["size"].isin(constants.SIZES)].reset_index(drop=True)
    lost = set(constants.SIZES) - set(d["size"])
    if lost:
        raise ValueError(f"{project} {version}：N の候補がそろっていません（{sorted(lost)}）")
    return d


def cycle(rel_df: pd.DataFrame, project: str, version: str) -> tuple[date, date]:
    """周期の始まり cs と終わり ce（リリースの日）。精度表と同じ決まり。"""
    cs, ce = get_release_cycle(rel_df, project, version)
    return cs.date(), ce.date()


def selected_sizes() -> dict[str, str]:
    """{リポジトリ -> 代表の N のラベル}。"""
    sel = json.loads(constants.selected_path().read_text(encoding="utf-8"))
    return {p: v["label"] for p, v in sel.items()}
