"""生予測・指標テーブルの保存/読込（design.md §8）。2 段保存で後から再計算なしに指標追加・描画選択。

- predictions.csv.gz : Change ごと (day, window, seed, change_id, y_true, score)
- metrics.csv        : (day, window, seed, カウント, missing, missing_reason, 各指標...)
- windows.json       : 確認用の窓長（extra）だけ。名前ごとの実際の日数（design.md §20.5）
出力先: <OUTPUT_ROOT>/<project>/<version>/
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from analysis.preliminary.lookback_window import constants

_PRED_COLUMNS = ["day", "window", "seed", "change_id", "y_true", "score"]


def version_dir(project: str, version: str) -> Path:
    return constants.OUTPUT_ROOT / project / version


def save_predictions(rows: list[tuple], project: str, version: str, device: str | None = None) -> Path | None:
    """生予測を predictions.csv.gz に保存。device は回した機械（predictions_meta.json に残す。pretrained_encoders/design.md §14.5）。"""
    d = version_dir(project, version)
    d.mkdir(parents=True, exist_ok=True)
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=_PRED_COLUMNS)
    path = d / "predictions.csv.gz"
    df.to_csv(path, index=False, compression="gzip")
    with open(d / "predictions_meta.json", "w", encoding="utf-8") as f:
        json.dump({"project": project, "version": version, "columns": _PRED_COLUMNS,
                   "n_rows": len(df), "device": device,
                   "note": "y_true=Δ以内レビューの2値, score=正例確率。window='general'は汎用ヘッド。"
                           "再学習なしで指標を計算し直せる。"},
                  f, ensure_ascii=False, indent=2)
    return path


def save_metrics(metric_rows: list[dict], project: str, version: str) -> Path:
    """指標テーブルを metrics.csv に保存。"""
    d = version_dir(project, version)
    d.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(metric_rows)
    path = d / "metrics.csv"
    df.to_csv(path, index=False)
    return path


def save_windows(prev_days: int, windows: dict[str, int], project: str, version: str) -> Path:
    """確認用の窓長の実際の日数を windows.json に保存（design.md §20.5）。"""
    d = version_dir(project, version)
    d.mkdir(parents=True, exist_ok=True)
    path = d / "windows.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"project": project, "version": version, "prev_cycle_days": prev_days, "windows_days": windows,
                   "note": "r で始まる名前は、1 つ前のリリース期間の長さ（prev_cycle_days）に対する割合（%）を日数に直したもの。"},
                  f, ensure_ascii=False, indent=2)
    return path


def load_predictions(project: str, version: str) -> pd.DataFrame:
    return pd.read_csv(version_dir(project, version) / "predictions.csv.gz", compression="gzip")


def load_metrics(project: str, version: str) -> pd.DataFrame:
    return pd.read_csv(version_dir(project, version) / "metrics.csv")
