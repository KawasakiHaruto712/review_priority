"""RQ2 評価日ごとに適した日数 N（release_best_size/design.md §12）。窓長の調査の出力を読むだけで、学習し直さない。

実行:
    python -m analysis.rq2.release_best_size.main --variant posw
    読む → 日ごとの値（5 seed の中央値）→ 日ごとの 1 位と上がり幅 → 偶然と比べる → 出力
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd

from src.common.data_loader import load_release_dates
from src.model import variant
from analysis.rq2.release_best_size import best, chance, constants, readers, summary, writers

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)


def build(rel_df: pd.DataFrame) -> pd.DataFrame:
    """全リポジトリ × 全版 × 全評価日の行（daily.csv）。"""
    selected = readers.selected_sizes()
    parts = []
    for project in constants.PROJECTS:
        for version in readers.versions(project):
            cs, ce = readers.cycle(rel_df, project, version)
            g = best.version_rows(project, version, readers.size_metrics(project, version), cs, ce, selected[project])
            logger.info(f"{project} {version}：評価日 {len(g)} 日のうち 6 通りがそろう日 {int(g['complete'].sum())} 日")
            parts.append(g)
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    out = constants.OUTPUT_ROOT
    variant.warn_if_exists(out / "daily.csv", "評価日ごとに適した日数 N")
    daily = build(load_release_dates())
    wins = {key: best.winners(g) for key, g in daily.groupby(["project", "version"], sort=False)}
    writers.write_all(daily, summary.run(daily), pd.DataFrame(chance.compare(wins)), out)
    logger.info(f"{len(daily)} 日 → {out}")


def _parse_args():
    ap = argparse.ArgumentParser(description="評価日ごとに適した日数 N")
    variant.add_argument(ap)          # 省略すると重みあり版（design.md §7）
    return ap.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    v = variant.apply(variant.resolve(args.variant, writing=False), constants)
    constants.set_variant_roots(v)
    main()
