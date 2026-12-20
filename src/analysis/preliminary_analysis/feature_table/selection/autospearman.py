"""順位相関と AutoSpearman の 1 段目（design.md §3.2）。

AutoSpearman：Jiarpakdee・Tantithamthavorn・Treude 2018（ICSME。arXiv 1806.09791）の Algorithm 1 の Line 1〜10 と、
著者の R パッケージ Rnalytica の get.automated.spearman。2 段目の VIF は使わない（§3.1）。
~~6 件のリポジトリをまとめるため、相関の強い組の判定と「組の外との |ρ| の平均」を、リポジトリごとの値から作る（本人判断）。~~
2026-12-16 改めた：**リポジトリごと**に、そのリポジトリの候補の相関行列だけで行う（§3.5 の 4）。6 件をまとめる決まりは消した。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def spearman_matrix(x: np.ndarray) -> np.ndarray:
    """列ごとの Spearman の順位相関行列（各列を同順位は平均の順位にし、ピアソンの相関を取る）。

    値が一定の列（標準偏差 0）は、その列の行と列を NaN にする（ρ が出ない。§3.2 の 3）。
    """
    n, p = x.shape
    r = np.empty((n, p), dtype=np.float64)
    for j in range(p):
        r[:, j] = rankdata(x[:, j], method="average")
    r -= r.mean(axis=0)
    norm = np.sqrt(np.einsum("ij,ij->j", r, r))
    cov = r.T @ r
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = cov / np.outer(norm, norm)
    const = norm == 0
    rho[const, :] = np.nan
    rho[:, const] = np.nan
    np.fill_diagonal(rho, np.where(const, np.nan, 1.0))
    return np.clip(rho, -1.0, 1.0)


class UndefinedCorrelation(ValueError):
    """候補に ρ が出ない列がある（値が一定の列は相関の前に外すので、起きないはず。§3.5 の 3）。"""


def check_defined(names: list[str], rho: np.ndarray) -> None:
    bad = [n for k, n in enumerate(names) if np.isnan(rho[k, k])]
    if bad:
        raise UndefinedCorrelation(f"ρ が出ない列が候補に残っています（値が一定の列を先に外すこと）: {bad}")


def strong_pairs(rho: np.ndarray, threshold: float) -> list[tuple[int, int]]:
    """相関が強い組（i < j、|ρ| ≥ 閾値）。並びは |ρ| の大きい順、同じなら特徴量の並び順（§3.2 の 6・§3.5 の 4）。"""
    a = np.abs(rho)
    p = len(a)
    pairs = [(i, j) for i in range(p) for j in range(i + 1, p) if a[i, j] >= threshold]
    pairs.sort(key=lambda ij: (-a[ij], ij[0], ij[1]))
    return pairs


def other_mean(rho: np.ndarray, i: int, j: int) -> float:
    """特徴量 i の「組の外の特徴量との |ρ| の平均」。組 (i, j) 以外の全候補（相関で落としたものも含む。
    論文の Algorithm 1 の M − {mi, mj}・R の実装と同じ）との |ρ| の平均。組の外がなければ 0。"""
    mask = np.ones(len(rho), dtype=bool)
    mask[[i, j]] = False
    return float(np.abs(rho[i, mask]).mean()) if mask.any() else 0.0


def auto_spearman(names: list[str], rho: np.ndarray, threshold: float) -> tuple[list[str], list[dict]]:
    """1 件のリポジトリの AutoSpearman の 1 段目。残す特徴量（元の並び）と、手順の記録を返す（§3.2 の 6・§3.3・§3.5 の 4）。

    names と rho は、そのリポジトリの候補（代わりの値の入る列と値が一定の列を外した後）だけ。
    強い組から順に、組の外との |ρ| の平均が小さい方を残し、大きい方を落とす。同じなら組の先（特徴量の並びで前）を残す。
    落とした特徴量を含む組は、それ以降は見ない。
    """
    check_defined(names, rho)
    dropped: set[int] = set()
    steps: list[dict] = []
    for i, j in strong_pairs(rho, threshold):
        if i in dropped or j in dropped:
            continue
        mi, mj = other_mean(rho, i, j), other_mean(rho, j, i)
        keep, drop = (i, j) if mi <= mj else (j, i)
        dropped.add(drop)
        steps.append({"step": len(steps) + 1, "feature_a": names[i], "feature_b": names[j],
                      "rho": float(rho[i, j]), "other_mean_a": mi, "other_mean_b": mj,
                      "kept": names[keep], "dropped": names[drop]})
    kept = [n for k, n in enumerate(names) if k not in dropped]
    return kept, steps
