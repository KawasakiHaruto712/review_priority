"""精度表をならす（design.md §17.6）：R の mgcv（smooth.R）を呼ぶ。Mac で行う。

- 入力は seed_median.csv.gz（1 版）。出力は同じフォルダの smooth_<指標>.csv.gz と smooth_<指標>_meta.json。
- 値 ＝ β₀ ＋ 滑らかな面 f(評価日, ずれ) ＋ 評価日ごとのばらつき b(評価日) ＋ 残り。図に使うのは β₀ ＋ f（列 fit）。
  同じ評価日のマスは同じ Change で評価するので、難しい日は縦一列がそろって下がる。b を分けないと、その落ち込みが面に残る。
- 重みと曜日の項は入れない（2026-12-23。本人判断）。
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

from analysis.rq1.concept_drift_detection import constants, result_writer

R_SCRIPT = Path(__file__).with_name("smooth.R")


def smooth_paths(version_dir: Path, metric: str) -> tuple[Path, Path]:
    d = Path(version_dir)
    return d / f"smooth_{metric}.csv.gz", d / f"smooth_{metric}_meta.json"


def smooth_version(version_dir: Path, metric: str, k: tuple[int, int] = constants.SMOOTH_K) -> dict:
    """1 版 × 1 指標をならして保存し、メタ（自由度・k の確かめ・時間）を返す。"""
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Rscript がありません（ならす処理は R の mgcv を入れた Mac で行います。design.md §17.6）")
    df, meta = result_writer.load_seed_median(version_dir)
    days = sorted(df["day"].unique())
    x = df["day"].map({d: i for i, d in enumerate(days)})
    data = pd.DataFrame({"x": x, "d": df["distance"], "value": df[metric]})
    if data.loc[data["value"].notna(), "x"].nunique() < 3:
        raise ValueError(f"[{meta['project']} {meta['version']}] {metric} の値のある評価日が 3 日未満なので、ならせません")
    with tempfile.TemporaryDirectory() as tmp:
        src, dst, js = (Path(tmp) / n for n in ("in.csv", "out.csv", "meta.json"))
        data.to_csv(src, index=False)
        r = subprocess.run([rscript, "--vanilla", str(R_SCRIPT), str(src), str(dst), str(js), str(k[0]), str(k[1])],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"R の処理が失敗しました：{r.stderr.strip()[-2000:]}")
        fit, info = pd.read_csv(dst), json.loads(js.read_text(encoding="utf-8"))
    out = pd.DataFrame({"day": df["day"].to_numpy(), "distance": df["distance"].to_numpy(),
                        "fit": fit["fit"].to_numpy(), "se": fit["se"].to_numpy(),
                        "day_effect": fit["day_effect"].to_numpy()})
    path, meta_path = smooth_paths(version_dir, metric)
    out.to_csv(path, index=False, compression="gzip", float_format="%.8g")
    info = {"project": meta["project"], "version": meta["version"], "metric": metric,
            "weight": "なし", "n_missing_cells": int(df[metric].isna().sum()), **info}
    meta_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info
