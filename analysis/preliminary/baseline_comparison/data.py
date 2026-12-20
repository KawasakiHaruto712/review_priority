"""表を読み、学習データ（全期間）と評価日の集合を作る（design.md §1・§3.1・§4）。"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from src.analysis.preliminary_analysis.feature_table import constants as FT
from src.analysis.preliminary_analysis.feature_table.build import table as ftable

logger = logging.getLogger(__name__)


@dataclass
class TrainData:
    """学習に使う全期間のレコード（t の日の昇順）。

    days:   [行数] の t の日（datetime64[D]）
    feats:  [行数, 特徴量の数] の float32
    labels: [行数] の 0/1（int8）
    """
    days: np.ndarray
    feats: np.ndarray
    labels: np.ndarray

    def prefix_len(self, day: date) -> int:
        """day より前の日（day − 1 まで）の行の数。学習に使うのは先頭からこの数の行（design.md §3.1）。"""
        return int(np.searchsorted(self.days, np.datetime64(day, "D"), side="left"))


class MissingTableError(RuntimeError):
    """表が無い（作ると数時間かかるので、作らずに止める。design.md §4）。"""


def load_checked(project: str, period: str, rel_df, root: Path = FT.TABLE_ROOT) -> tuple[dict, dict]:
    """表を読む。無ければ止め、指紋が今のコードと違えば警告して続ける（ensure_table と同じ扱い。ただし作らない）。

    返す値：(表の辞書（79 列のまま）, *_meta.json の中身)。
    """
    path, meta_path = ftable.table_paths(project, period, root)
    if not path.exists():
        raise MissingTableError(f"[{project}] {period} の表がありません：{path}"
                                f"（python3 -m src.analysis.preliminary_analysis.feature_table.build {project} --period {period} で作ってから回す）")
    diffs = ftable.check_table(project, period, root, rel_df)
    if diffs:
        logger.warning(f"[{project}] {period} の表は今のコード・データと違う条件で作られています（違い：{', '.join(diffs)}）。止めずに続けます")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return ftable.load_table(project, period, None, root), meta


def _columns(tab: dict, features: list[str]) -> np.ndarray:
    names = [str(n) for n in tab["feature_names"]]
    pos = {n: i for i, n in enumerate(names)}
    missing = [n for n in features if n not in pos]
    if missing:
        raise KeyError(f"表にない特徴量: {missing}")
    return tab["features"][:, [pos[n] for n in features]]


def combine_train(pretrain: dict, eval_tab: dict, features: list[str]) -> TrainData:
    """事前学習の表と評価期間の表をつなぐ（design.md §3.1）。

    事前学習の表は、評価期間の表の始まりの日より前の行だけを使う（重なる日は評価期間の表だけ。同じ (Change, t) を二重に入れない）。
    """
    eval_days = eval_tab["t"].astype("datetime64[D]")
    pre_days = pretrain["t"].astype("datetime64[D]")
    if len(eval_days):
        start = eval_days.min()
        keep = pre_days < start
    else:
        keep = np.ones(len(pre_days), dtype=bool)
    days = np.concatenate([pre_days[keep], eval_days])
    feats = np.concatenate([_columns(pretrain, features)[keep], _columns(eval_tab, features)]).astype(np.float32)
    labels = np.concatenate([pretrain["label"][keep], eval_tab["label"]]).astype(np.int8)
    if len(days) > 1 and np.any(days[1:] < days[:-1]):
        raise ValueError("学習データの t が日の昇順になっていません（表の並びが想定と違う）")
    if not np.all(np.isfinite(feats)):
        bad = [features[j] for j in np.flatnonzero(~np.all(np.isfinite(feats), axis=0))]
        raise ValueError(f"特徴量に NaN・無限大があります：{bad}（design.md §2）")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("ラベルが 0/1 ではありません")
    return TrainData(days=days, feats=feats, labels=labels)
