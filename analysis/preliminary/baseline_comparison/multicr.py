"""MULTICR（Chouchen ら 2024）：「特徴量 ≤ しきい値」などの条件を論理演算でつないだ規則を、多目的の進化計算で作る（design.md §9.4・§9.6）。

- 規則：葉 ＝ 特徴量・しきい値・比べ方（≤・≥・＝）、枝 ＝ AND・OR・XOR。規則が真なら「1 日以内にレビューされる」
  しきい値はその特徴量の学習データの最小〜最大から一様に選ぶ。比べ方は、学習データの値で決める：
  値が整数だけの特徴量は ≤・≥・＝（しきい値も整数）、小数のある特徴量は ≤・≥、値が 2 種類だけの特徴量（あり・なし）は ＝
- 目的（どちらも大きくする）：正例の再現率、負例の再現率
- 進化：IBEA（超体積による比べ方）。最初の規則は、深さを選んでから half-and-half で作る。変化は部分木の交叉と、点ごとの突然変異
- 最後の規則：残った規則のうち、2 つの目的でほかに負けていないもの（パレート最適）から、学習データの MCC が最大のもの

著者の公開コードは写しておらず、論文の説明に沿って作った。規則の判定は、行を 1 ビットずつに詰めて速く計算する。
"""
from __future__ import annotations

import json
import logging
import math
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from analysis.preliminary.baseline_comparison import constants as C
from analysis.preliminary.baseline_comparison.data import ReleaseTrain
from analysis.preliminary.baseline_comparison.models import ReleaseModel

logger = logging.getLogger(__name__)

# 規則の形：葉は (比べ方, 特徴量の番号, しきい値)、枝は (演算, 左, 右)。変えるときは作り直す（tuple なので共有してよい）
FUNCTIONS = ("AND", "OR", "XOR")
_OPS = {"AND": np.bitwise_and, "OR": np.bitwise_or, "XOR": np.bitwise_xor}
CACHE_BYTES = 1 << 30              # 葉の判定を覚えておくメモリの上限


def is_leaf(tree: tuple) -> bool:
    return tree[0] not in _OPS


def depth(tree: tuple) -> int:
    """木の深さ（葉だけなら 1）。"""
    return 1 if is_leaf(tree) else 1 + max(depth(tree[1]), depth(tree[2]))


def size(tree: tuple) -> int:
    return 1 if is_leaf(tree) else 1 + size(tree[1]) + size(tree[2])


def compare(leaf: tuple, column: np.ndarray) -> np.ndarray:
    op, _j, thr = leaf
    return column <= thr if op == "<=" else column >= thr if op == ">=" else column == thr


def judge_rows(tree: tuple, feats: np.ndarray) -> np.ndarray:
    """行ごとの判定（bool）。予測に使う。"""
    if is_leaf(tree):
        return compare(tree, feats[:, tree[1]])
    return _OPS[tree[0]](judge_rows(tree[1], feats), judge_rows(tree[2], feats))


def to_text(tree: tuple, names: list[str]) -> str:
    if is_leaf(tree):
        return f"{names[tree[1]]} {tree[0]} {tree[2]:.6g}"
    return f"({to_text(tree[1], names)} {tree[0]} {to_text(tree[2], names)})"


def pack(mask: np.ndarray) -> np.ndarray:
    """bool の列を 64 ビットの整数の列に詰める（余りは 0）。"""
    b = np.packbits(mask)
    return np.concatenate([b, np.zeros(-len(b) % 8, dtype=np.uint8)]).view(np.uint64)


class Evaluator:
    """学習データの上で、規則の 正しく正例とした数・正しく負例とした数 を数える。"""

    def __init__(self, feats: np.ndarray, labels: np.ndarray):
        self.cols = [np.ascontiguousarray(feats[:, j]) for j in range(feats.shape[1])]
        y = labels == 1
        self.y, self.n = pack(y), len(y)
        self.n_pos, self.n_neg = int(y.sum()), int(len(y) - y.sum())
        self._cache: OrderedDict = OrderedDict()
        self._max = max(1, CACHE_BYTES // max(1, self.y.nbytes))
        self._lock = threading.Lock()

    def _leaf(self, leaf: tuple) -> np.ndarray:
        with self._lock:
            hit = self._cache.get(leaf)
            if hit is not None:
                self._cache.move_to_end(leaf)
                return hit
        m = pack(compare(leaf, self.cols[leaf[1]]))
        with self._lock:
            self._cache[leaf] = m
            if len(self._cache) > self._max:
                self._cache.popitem(last=False)
        return m

    def _bits(self, tree: tuple) -> np.ndarray:
        if is_leaf(tree):
            return self._leaf(tree)
        a, b = self._bits(tree[1]), self._bits(tree[2])
        out = None if is_leaf(tree[1]) else a          # 途中の結果は使い回す（葉は覚えてあるので書き換えない）
        return _OPS[tree[0]](a, b, out=out)

    def confusion(self, tree: tuple) -> tuple[int, int]:
        """(TP, TN)。"""
        bits = self._bits(tree)
        tp = int(np.bitwise_count(bits & self.y).sum())
        fp = int(np.bitwise_count(bits).sum()) - tp
        return tp, self.n_neg - fp

    def recalls(self, tree: tuple) -> tuple[float, float]:
        """2 つの目的：（正例の再現率, 負例の再現率）。"""
        tp, tn = self.confusion(tree)
        return tp / self.n_pos, tn / self.n_neg

    def mcc(self, tree: tuple) -> float:
        tp, tn = self.confusion(tree)
        fn, fp = self.n_pos - tp, self.n_neg - tn
        d = math.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return (float(tp) * tn - float(fp) * fn) / d if d > 0 else 0.0


class RuleMaker:
    """規則を乱数で作り、変える。"""

    def __init__(self, feats: np.ndarray, rng: np.random.Generator, params: dict):
        self.rng, self.p = rng, params
        self.ranges = []                              # (特徴量の番号, 最小, 最大, 値の種類：two・int・real)
        for j in range(feats.shape[1]):
            c = feats[:, j]
            lo, hi = float(c.min()), float(c.max())
            if lo < hi:                               # 値が 1 種類だけの特徴量は、条件にならないので使わない
                kind = "two" if np.all((c == lo) | (c == hi)) else "int" if np.all(c == np.rint(c)) else "real"
                self.ranges.append((j, lo, hi, kind))
        if not self.ranges:
            raise ValueError("条件に使える特徴量がありません（全部の値が 1 種類）")

    def leaf(self) -> tuple:
        j, lo, hi, kind = self.ranges[self.rng.integers(len(self.ranges))]
        if kind == "two":                             # ≤・≥ は「＝」と同じか、全部の行で真になるだけなので使わない
            return ("=", j, lo if self.rng.random() < 0.5 else hi)
        if kind == "int":
            return (("<=", ">=", "=")[self.rng.integers(3)], j, float(self.rng.integers(int(lo), int(hi) + 1)))
        return ("<=" if self.rng.random() < 0.5 else ">=", j, float(self.rng.uniform(lo, hi)))

    def function(self) -> str:
        return FUNCTIONS[self.rng.integers(len(FUNCTIONS))]

    def _build(self, max_depth: int, full: bool) -> tuple:
        # full は深さの上限まで枝を置く。grow は枝と葉を半々で選ぶ（上限に達したら葉）
        if max_depth <= 1 or (not full and self.rng.random() < 0.5):
            return self.leaf()
        return (self.function(), self._build(max_depth - 1, full), self._build(max_depth - 1, full))

    def new(self) -> tuple:
        """half-and-half：深さの上限を選び、full と grow を半々で使う。"""
        return self._build(int(self.rng.integers(2, self.p["max_init_depth"] + 1)), bool(self.rng.random() < 0.5))

    def mutate(self, tree: tuple) -> tuple:
        """点ごとの突然変異：それぞれの点を、確率 mutation_rate で同じ種類の別の点に替える（木の形は変わらない）。"""
        hit = self.rng.random() < self.p["mutation_rate"]
        if is_leaf(tree):
            return self.leaf() if hit else tree
        return (self.function() if hit else tree[0], self.mutate(tree[1]), self.mutate(tree[2]))

    def _point(self, tree: tuple) -> tuple[int, ...]:
        """交叉する部分木の場所（根からの道筋。1 ＝ 左、2 ＝ 右）。確率 function_crossover_probability で枝、残りは葉から選ぶ。"""
        inner, leaves, stack = [], [], [((), tree)]
        while stack:
            path, t = stack.pop()
            if is_leaf(t):
                leaves.append(path)
            else:
                inner.append(path)
                stack += [(path + (1,), t[1]), (path + (2,), t[2])]
        pool = inner if inner and self.rng.random() < self.p["function_crossover_probability"] else leaves
        return pool[self.rng.integers(len(pool))]

    def cross(self, a: tuple, b: tuple) -> tuple[tuple, tuple]:
        """部分木の交叉。深さの上限を超えた子は、元の親のままにする。"""
        if self.rng.random() >= self.p["crossover_rate"]:
            return a, b
        pa, pb = self._point(a), self._point(b)
        c, d = _put(a, pa, _get(b, pb)), _put(b, pb, _get(a, pa))
        lim = self.p["max_variation_depth"]
        return (c if depth(c) <= lim else a), (d if depth(d) <= lim else b)


def _get(tree: tuple, path: tuple) -> tuple:
    for k in path:
        tree = tree[k]
    return tree


def _put(tree: tuple, path: tuple, sub: tuple) -> tuple:
    if not path:
        return sub
    out = list(tree)
    out[path[0]] = _put(tree[path[0]], path[1:], sub)
    return tuple(out)


# ── IBEA ────────────────────────────────────────────────

def indicator_matrix(obj: np.ndarray, rho: float) -> np.ndarray:
    """超体積の差 I[a, b]（小さくする目的を 0〜1 にそろえてから計算。参照点は rho）。

    a が b に勝つか同じなら H(b) − H(a)（負か 0）、そうでなければ b だけが占める体積。
    """
    lo, hi = obj.min(axis=0), obj.max(axis=0)
    z = (obj - lo) / np.where(hi > lo, hi - lo, 1.0)
    vol = np.prod(rho - z, axis=1)
    both = np.prod(rho - np.maximum(z[:, None, :], z[None, :, :]), axis=2)
    wins = np.all(z[:, None, :] <= z[None, :, :], axis=2)
    return np.where(wins, vol[None, :] - vol[:, None], vol[None, :] - both)


def ibea_select(obj: np.ndarray, keep: int, kappa: float, rho: float) -> tuple[np.ndarray, np.ndarray]:
    """適応度の最も低いものを 1 つずつ外し、keep 個を残す。(残した番号, その適応度) を返す。適応度は大きいほど良い。"""
    ind = indicator_matrix(obj, rho)
    c = np.abs(ind).max()
    e = np.exp(-ind / ((c if c > 0 else 1.0) * kappa))
    np.fill_diagonal(e, 0.0)
    alive = np.ones(len(obj), dtype=bool)
    fit = -e.sum(axis=0)
    for _ in range(len(obj) - keep):
        worst = int(np.argmin(np.where(alive, fit, np.inf)))
        alive[worst] = False
        fit += e[worst]
    idx = np.flatnonzero(alive)
    return idx, -e[np.ix_(idx, idx)].sum(axis=0)       # 引き算の誤差が溜まらないよう、残ったものだけで計算し直す


def pareto_front(obj: np.ndarray) -> np.ndarray:
    """ほかに負けていないものの番号（小さくする目的）。"""
    le = np.all(obj[:, None, :] <= obj[None, :, :], axis=2)
    lt = np.any(obj[:, None, :] < obj[None, :, :], axis=2)
    return np.flatnonzero(~np.any(le & lt, axis=0))


def evolve(feats: np.ndarray, labels: np.ndarray, seed: int, params: dict, n_jobs: int = 1) -> dict:
    """規則を進化させ、最後に使う規則とパレート最適の一覧を返す。"""
    rng = np.random.default_rng(seed)
    make, ev = RuleMaker(feats, rng, params), Evaluator(feats, labels)
    n = params["population"]
    log_every = max(1, params["evaluations"] // n // 10)
    with ThreadPoolExecutor(max(1, n_jobs)) as pool:   # 乱数は使わない計算だけを並べるので、コアの数で結果は変わらない
        def objectives(trees):
            return -np.array(list(pool.map(ev.recalls, trees)))        # 小さくする形にそろえる

        pop = [make.new() for _ in range(n)]
        obj = objectives(pop)
        used = n
        _, fit = ibea_select(obj, n, params["ibea_kappa"], params["hypervolume_rho"])
        gen = 0
        while used < params["evaluations"]:
            m = min(n, params["evaluations"] - used)
            children: list[tuple] = []
            while len(children) < m:
                pick = rng.integers(n, size=4)          # 2 つずつ比べて、適応度の大きいほうを親にする
                a, b = (i if fit[i] >= fit[j] else j for i, j in (pick[:2], pick[2:]))
                children += [make.mutate(t) for t in make.cross(pop[a], pop[b])]
            children = children[:m]
            allp, allo = pop + children, np.concatenate([obj, objectives(children)])
            used += m
            keep, fit = ibea_select(allo, n, params["ibea_kappa"], params["hypervolume_rho"])
            pop, obj = [allp[i] for i in keep], allo[keep]
            gen += 1
            if gen % log_every == 0:
                logger.info(f"MULTICR seed {seed}：評価 {used:,}/{params['evaluations']:,}・再現率の平均の最大 "
                            f"{-obj.mean(axis=1).min():.3f}・木の大きさの平均 {np.mean([size(t) for t in pop]):.0f}")
        front = list(dict.fromkeys(pop[i] for i in pareto_front(obj)))
        scored = [(ev.mcc(t), t) for t in front]
    best = max(scored, key=lambda x: (x[0], -size(x[1])))        # MCC が同じなら小さい規則
    return {"rule": best[1], "mcc": best[0], "evaluations": used,
            "front": [(mcc, *ev.recalls(t), t) for mcc, t in scored]}


class MulticrModel(ReleaseModel):
    name = "multicr"

    def __init__(self, features: list[str]):
        self.features = list(features)

    def fit(self, train: ReleaseTrain, seed: int, n_jobs: int) -> "MulticrModel":
        self.res = evolve(train.feats, train.labels, seed, C.MODEL_PARAMS["multicr"], n_jobs)
        return self

    def score(self, day_set) -> np.ndarray:
        return judge_rows(self.res["rule"], np.asarray(day_set.feats, dtype=np.float32)).astype(float)

    def save(self, stem: Path) -> None:
        r = self.res
        out = {"features": self.features, "rule": r["rule"], "rule_text": to_text(r["rule"], self.features),
               "train_mcc": r["mcc"], "evaluations": r["evaluations"], "params": C.MODEL_PARAMS["multicr"],
               "pareto_front": [{"train_mcc": a, "recall_pos": p, "recall_neg": q, "rule_text": to_text(t, self.features)}
                                for a, p, q, t in r["front"]]}
        stem.with_name(stem.name + "_rule.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    def info(self) -> dict:
        return {"train_mcc": self.res["mcc"], "rule_size": size(self.res["rule"]), "n_pareto": len(self.res["front"])}
