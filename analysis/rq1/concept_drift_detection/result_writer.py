"""精度表の結果の書き出しと読み込み（design.md §17.5。2026-12-22 に日単位へ改めた）。

版ごとの出力（<OUTPUT_ROOT>/<project>/<model>/<version>/）：
- daily_metrics.csv.gz      : (評価日, ずれ d, seed) ごとの指標一式。distance = "general" は汎用ヘッド
- tables/<指標>_1cycle.csv  : 行 ＝ ずれ d（日。0 〜 L_v − 1）、列 ＝ 評価日。マスは seed 中央値
- tables/<指標>_2cycles.csv : 同じ表のすべてのずれ（0 〜 2 L_v − 1）
- seed_median.csv.gz        : 図とならす処理の入力。seed 中央値だけの軽いファイル（サーバから Mac へは、これと次だけを取り込む）
- seed_median_meta.json     : 周期の始まりと長さ・深さ・リリースの境目など
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.rq1.concept_drift_detection import constants
from analysis.rq1.concept_drift_detection.daily_table import REASONS, DailyResult

DAILY_FILE = "daily_metrics.csv.gz"
MEDIAN_FILE = "seed_median.csv.gz"
MEDIAN_META_FILE = "seed_median_meta.json"


def _frame(res: DailyResult, k: int, distance, reason, n_pos_t, n_neg_t, values) -> pd.DataFrame:
    """1 seed ぶんの行（評価日 × ずれ を 1 列に並べたもの）。"""
    reps = np.size(distance)
    days = np.repeat([d.isoformat() for d in res.eval_days], reps)
    df = pd.DataFrame({
        "day": days, "distance": np.tile(distance, len(res.eval_days)), "seed": res.seeds[k],
        "n_pos_eval": np.repeat(res.n_pos_eval, reps), "n_neg_eval": np.repeat(res.n_neg_eval, reps),
        "n_pos_train": np.ravel(n_pos_t), "n_neg_train": np.ravel(n_neg_t),
        "missing": (np.ravel(reason) != 0).astype(int),
        "missing_reason": np.array(REASONS, dtype=object)[np.ravel(reason)]})
    return pd.concat([df, pd.DataFrame(values.reshape(-1, len(res.metric_names)), columns=res.metric_names)], axis=1)


def write_daily_metrics(res: DailyResult, meta: dict, out_dir: Path) -> Path:
    """(評価日, ずれ, seed) ごとの指標を書く。行が多い版で数百万行になるので、seed ごとに書き足す。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / DAILY_FILE
    n_rows, columns, E = 0, [], len(res.eval_days)
    with gzip.open(path, "wt", encoding="utf-8", newline="", compresslevel=5) as fh:
        for k in range(res.probe.shape[0]):
            none = np.full(E, -1)
            for df in (_frame(res, k, ["general"], res.general_reason, none, none, res.general[k]),
                       _frame(res, k, np.arange(res.depth), res.reason[k], res.n_pos_train, res.n_neg_train, res.probe[k])):
                df.to_csv(fh, index=False, header=(n_rows == 0))
                n_rows, columns = n_rows + len(df), list(df.columns)
    _write_json(out_dir / "daily_metrics_meta.json", {
        **meta, "columns": columns, "n_rows": n_rows,
        "note": "評価日ごと（Δ=1）の指標。distance は時期のずれ d（日。0 ＝ 窓長の調査の窓）、distance='general' は汎用ヘッド。"
                "学習の窓 ＝ [評価日 − 1 − d − 窓長 ＋ 1, 評価日 − 1 − d]。"})
    return path


def load_daily_metrics(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, compression="gzip", dtype={"distance": str}, keep_default_na=True)


def write_tables(res: DailyResult, cycle_len: int, out_dir: Path) -> None:
    """指標ごとの精度表（seed 中央値）を、1 周期ぶん・2 周期ぶんで書く。"""
    out_dir = Path(out_dir) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    med = res.median()
    cols = [d.isoformat() for d in res.eval_days]
    for j, m in enumerate(res.metric_names):
        t = pd.DataFrame(med[:, :, j].T, index=pd.RangeIndex(res.depth, name="distance"), columns=cols)
        t.iloc[:cycle_len].to_csv(out_dir / f"{m}_1cycle.csv", float_format="%.6g")
        t.to_csv(out_dir / f"{m}_2cycles.csv", float_format="%.6g")


def write_seed_median(res: DailyResult, meta: dict, out_dir: Path) -> Path:
    """図とならす処理の入力（seed 中央値。PLOT_METRICS だけ）を書く。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    med, D = res.median(), res.depth
    df = pd.DataFrame({"day": np.repeat([d.isoformat() for d in res.eval_days], D),
                       "distance": np.tile(np.arange(D), len(res.eval_days)),
                       "n_pos_eval": np.repeat(res.n_pos_eval, D), "n_neg_eval": np.repeat(res.n_neg_eval, D)})
    for m in constants.PLOT_METRICS:
        df[m] = med[:, :, res.metric_names.index(m)].ravel()
    path = out_dir / MEDIAN_FILE
    df.to_csv(path, index=False, compression="gzip", float_format="%.8g")
    _write_json(out_dir / MEDIAN_META_FILE, meta)
    return path


def load_seed_median(version_dir: Path) -> tuple[pd.DataFrame, dict]:
    d = Path(version_dir)
    return pd.read_csv(d / MEDIAN_FILE), json.loads((d / MEDIAN_META_FILE).read_text(encoding="utf-8"))


def to_grid(df: pd.DataFrame, meta: dict, column: str) -> np.ndarray:
    """(ずれ d, 評価日) の 2 次元配列（図用。行 0 ＝ d0、列 0 ＝ 周期の始まり）。"""
    g = df.pivot(index="distance", columns="day", values=column).sort_index().sort_index(axis=1).to_numpy(dtype=float)
    want = (int(meta["depth_days"]), int(meta["cycle_days"]))
    if g.shape != want:
        raise ValueError(f"表の大きさ {g.shape} が、メタの（深さ, 周期）{want} と違います")
    return g


def _write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
