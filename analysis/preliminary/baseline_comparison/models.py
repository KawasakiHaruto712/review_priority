"""リリースごとに 1 回学習する従来モデル（design.md §9.4・§9.6）。

どのモデルも同じ形で使う：fit(train, seed, n_jobs) → score(その日の集合) で、Change ごとの出力を 1 つ返す。
出力は、木の 4 モデルが確率、gpp が並べるための点数、multicr が判定（0／1）。設定は constants.MODEL_PARAMS。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from analysis.preliminary.baseline_comparison import constants as C
from analysis.preliminary.baseline_comparison.data import ReleaseTrain


class ReleaseModel:
    """1 つの版・1 つの seed のモデル。rule_k は上位 K 件で判定するモデル（gpp）だけが値を持つ。"""
    name = ""
    rule_k: int | None = None

    def fit(self, train: ReleaseTrain, seed: int, n_jobs: int) -> "ReleaseModel":
        raise NotImplementedError

    def score(self, day_set) -> np.ndarray:
        raise NotImplementedError

    def save(self, stem: Path) -> None:
        """作り直すと時間のかかるモデルだけが保存する（gpp の重み・multicr の規則。§9.8）。"""

    def info(self) -> dict:
        """run_meta.json の seed ごとの記録に足す値。"""
        return {}


def scale_pos_weight(labels: np.ndarray) -> float:
    """負例の数 ÷ 正例の数（§9.6。版ごとの学習の区間で数える）。"""
    n_pos = int(np.sum(labels))
    return float(len(labels) - n_pos) / n_pos


def make_tree(name: str, seed: int, n_jobs: int, labels: np.ndarray):
    """木の 4 モデルの分類器。"""
    p = dict(C.MODEL_PARAMS[name])
    if name == "brf":
        from imblearn.ensemble import BalancedRandomForestClassifier
        return BalancedRandomForestClassifier(**p, random_state=seed, n_jobs=n_jobs)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**p, random_state=seed, n_jobs=n_jobs)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(**p, scale_pos_weight=scale_pos_weight(labels), random_state=seed, n_jobs=n_jobs)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(**p, random_state=seed, n_jobs=n_jobs, verbose=-1)
    raise ValueError(f"木のモデルではありません：{name}")


class TreeModel(ReleaseModel):
    def __init__(self, name: str):
        self.name = name

    def fit(self, train: ReleaseTrain, seed: int, n_jobs: int) -> "TreeModel":
        self.clf = make_tree(self.name, seed, n_jobs, train.labels)
        self.clf.fit(train.feats, train.labels)
        self._pos = list(self.clf.classes_).index(1)
        return self

    def score(self, day_set) -> np.ndarray:
        import warnings
        with warnings.catch_warnings():                 # LightGBM は列名のない配列を渡すと毎回警告を出す（値には関係ない）
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            return self.clf.predict_proba(np.asarray(day_set.feats, dtype=np.float32))[:, self._pos]

    def info(self) -> dict:
        w = self.clf.get_params().get("scale_pos_weight") if self.name == "xgboost" else None
        return {} if w is None else {"scale_pos_weight": w}


def builder_for(name: str, *, train: ReleaseTrain, project: str, features: list[str], relations=None):
    """その版の全 seed で使う「モデルを 1 つ作る関数」。gpp は、seed によらない準備（線・K・標準化）をここで 1 回だけする。"""
    if name in ("brf", "rf", "xgboost", "lightgbm"):
        return lambda: TreeModel(name)
    if name == "multicr":
        from analysis.preliminary.baseline_comparison.multicr import MulticrModel
        return lambda: MulticrModel(features)
    if name == "gpp":
        from analysis.preliminary.baseline_comparison.gpp import GppModel, prepare
        if relations is None:
            raise ValueError("gpp には Change の関係（relations.py）が要ります")
        prepared = prepare(train, relations)
        return lambda: GppModel(prepared)
    raise ValueError(f"知らないモデルです：{name}")
