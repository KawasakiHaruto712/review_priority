"""表を読み、学習データを作る（design.md §1・§3.1・§4・§9.2）。

- combine_train：評価日ごとに作り直すとき（daily）。評価日の前日までの全期間
- release_train：リリースごとに作るとき（release）。1 つ前のリリースの日の前日の終わりまで
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np

from src.common import settings as pre
from src.features import table_constants as FT
from src.features import table as ftable
from src.features.sets import day_sets_until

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


@dataclass
class ReleaseTrain:
    """リリースごとの学習データ（design.md §9.2）。Transformer の事前学習と同じ区間・同じ行・同じ並び。

    sets:   日ごとの集合（TSet。t の昇順）。1 日を 1 つのグラフにする gpp が使う
    feats:  [行数, 特徴量の数] の float32（sets をつないだもの）
    labels: [行数] の 0/1（int8）
    end:    学習の区間の終わり（1 つ前のリリースの日の前日の終わり）
    """
    sets: list
    feats: np.ndarray
    labels: np.ndarray
    end: datetime

    @property
    def n_pos(self) -> int:
        return int(self.labels.sum())

    @property
    def n_neg(self) -> int:
        return int(len(self.labels) - self.labels.sum())


def release_train(pretrain: dict, end: datetime, features: list[str]) -> ReleaseTrain:
    """事前学習の表の始まり 〜 end を切り出す（design.md §9.2）。切り出しは Transformer の事前学習と同じ day_sets_until。"""
    sets = [s for s in day_sets_until(pretrain, end, features=features, max_set_size=pre.MAX_SET_SIZE) if len(s)]
    if not sets:
        raise ValueError(f"学習データがありません（〜 {end}）")
    feats = np.concatenate([np.asarray(s.feats, dtype=np.float32) for s in sets])
    labels = np.concatenate([np.asarray(s.labels) for s in sets]).astype(np.int8)
    check_values(feats, labels, features)
    return ReleaseTrain(sets=sets, feats=feats, labels=labels, end=end)


def check_values(feats: np.ndarray, labels: np.ndarray, features: list[str]) -> None:
    """特徴量が有限で、ラベルが 0/1 であることを確かめる（design.md §2）。"""
    if not np.all(np.isfinite(feats)):
        bad = [features[j] for j in np.flatnonzero(~np.all(np.isfinite(feats), axis=0))]
        raise ValueError(f"特徴量に NaN・無限大があります：{bad}（design.md §2）")
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError("ラベルが 0/1 ではありません")


class MissingTableError(RuntimeError):
    """表が無い（作ると数時間かかるので、作らずに止める。design.md §4）。"""


def load_checked(project: str, period: str, rel_df, root: Path = FT.TABLE_ROOT) -> tuple[dict, dict]:
    """表を読む。無ければ止め、指紋が今のコードと違えば警告して続ける（ensure_table と同じ扱い。ただし作らない）。

    返す値：(表の辞書（79 列のまま）, *_meta.json の中身)。
    """
    path, meta_path = ftable.table_paths(project, period, root)
    if not path.exists():
        raise MissingTableError(f"[{project}] {period} の表がありません：{path}"
                                f"（python3 -m src.features.build_table {project} --period {period} で作ってから回す）")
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
    check_values(feats, labels, features)
    return TrainData(days=days, feats=feats, labels=labels)
