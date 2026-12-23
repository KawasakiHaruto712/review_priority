"""「1 位の N は周期の中の位置と関係ない」とした場合との比べ（design.md §12.4 の 2。参考程度に扱う）。

- 偏りの大きさ：N ごとに、周期の始まりから足した「1 位になった日数 − 平均どおりならなるはずの日数」の 2 乗の平均を、
  全部の N で足したもの（÷ 日数）。ある N の 1 位が周期の一部にかたまるほど大きくなる。位置を区切らずに測れる。
- 入れ替え：版の中で、連続した日のかたまりを並べ替える（かたまりの切れ目は毎回ずらす）。
  リポジトリと全体の値は、版ごとの偏りの大きさの和で比べる。
"""
from __future__ import annotations

import numpy as np

from analysis.rq2.release_best_size import constants


def unevenness(w: np.ndarray) -> float:
    """1 位の表（日 × N）の偏りの大きさ。"""
    n = len(w)
    if n < 2:
        return 0.0
    c = np.cumsum(w - w.mean(axis=0), axis=0)
    return float((c ** 2).mean(axis=0).sum() / n)


def shuffle_blocks(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """0〜n−1 を長さ block のかたまりに切って並べ替えた順番（切れ目は毎回ずらす）。"""
    cuts = np.arange(rng.integers(1, block + 1), n, block)
    parts = np.split(np.arange(n), cuts)
    return np.concatenate([parts[i] for i in rng.permutation(len(parts))])


def compare(winners: dict[tuple[str, str], np.ndarray]) -> list[dict]:
    """{(project, version) -> 1 位の表} から、版ごと・リポジトリごと・全体の比べ。"""
    out = []
    for block in constants.CHANCE_BLOCK_DAYS:
        rng = np.random.default_rng(constants.CHANCE_SEED)
        observed = {k: unevenness(w) for k, w in winners.items()}
        drawn = {k: np.array([unevenness(w[shuffle_blocks(len(w), block, rng)]) if len(w) else 0.0
                              for _ in range(constants.CHANCE_REPEATS)]) for k, w in winners.items()}
        groups = [(p, v, [(p, v)]) for p, v in winners]
        groups += [(p, "all", [k for k in winners if k[0] == p]) for p in dict.fromkeys(p for p, _ in winners)]
        groups.append(("all", "all", list(winners)))
        for project, version, keys in groups:
            obs, dist = sum(observed[k] for k in keys), sum(drawn[k] for k in keys)
            out.append({"project": project, "version": version, "block_days": block,
                        "n_days": int(sum(len(winners[k]) for k in keys)), "observed": obs,
                        "chance_mean": float(dist.mean()), "chance_95": float(np.quantile(dist, 0.95)),
                        "p_value": float((1 + np.sum(dist >= obs - 1e-12)) / (1 + len(dist)))})
    return out
