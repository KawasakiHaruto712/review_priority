"""出力（design.md §12.5）：daily.csv・summary.csv・chance.csv・summary.md。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from analysis.rq2.release_best_size import constants, summary


def write_all(daily: pd.DataFrame, table: pd.DataFrame, chance: pd.DataFrame, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, df in (("daily", daily), ("summary", table), ("chance", chance)):
        df.to_csv(out / f"{name}.csv", index=False, encoding=constants.ENCODING)
    (out / "summary.md").write_text(summary.markdown(table, chance), encoding="utf-8")
