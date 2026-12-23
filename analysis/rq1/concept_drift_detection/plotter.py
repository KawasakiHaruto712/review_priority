"""日単位の精度表の図（design.md §17.6）。見やすさを比べるための 3 種類：
  1. raw     日ごとのマス（seed 中央値のまま）
  2. smooth  ならしたマス（ならした面の値で同じマスを塗る）
  3. contour ならした等高線
どれも、1 周期ぶん（ずれ ＜ L_v）と 2 周期ぶん（すべてのずれ）を描く。リリースの境目（斜めの線）と 1 周期の線（d ＝ L_v）を引く。
横軸 ＝ 周期の中の割合 u、縦軸 ＝ d ÷ L_v（下が d ＝ 0）。図の大きさは版によらず同じで、マスは 1 日ずつ。
"""
from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # 画面なしで保存
import matplotlib.pyplot as plt
from matplotlib import font_manager, ticker
import numpy as np
import pandas as pd

from analysis.rq1.concept_drift_detection import constants, result_writer, smoothing

logger = logging.getLogger(__name__)

_JP_FONT_CANDIDATES = [
    "Hiragino Sans", "Hiragino Kaku Gothic ProN", "YuGothic", "Yu Gothic",
    "Noto Sans CJK JP", "Noto Sans JP", "IPAexGothic", "TakaoGothic", "AppleGothic",
]


def _configure_japanese_font() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _JP_FONT_CANDIDATES:
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return
    logger.warning("日本語フォントが見つかりません。ラベルが文字化けする可能性があります。")


_configure_japanese_font()

CMAP = "RdYlGn"              # 良い＝緑・悪い＝赤（今までの図と同じ。§16）
X_LABEL = "評価日の位置（0 ＝ 周期の始まり、1 ＝ リリース）"
Y_LABEL = "時間的な距離（今回の周期の長さを 1 とする）"
TABLE_NAME = "時間的な距離 × 評価日の精度表"
KINDS = ("raw", "smooth", "contour")
KIND_NOTE = {"raw": "日ごと", "smooth": "ならしたマス", "contour": "ならした等高線"}
_METRIC_DISPLAY = {"f1_plugin": "F1-score"}


def metric_label(metric: str) -> str:
    """図に書く指標の名前（f1_plugin → F1-score）。"""
    return _METRIC_DISPLAY.get(metric, metric)


def release_offsets(meta: dict) -> list[float]:
    """リリースの境目の線 y ＝ u ＋ c の c（1 つ前 ＝ 0、2 つ前 ＝ L_{v−1} ÷ L_v、…。§17.4）。"""
    cs, L = date.fromisoformat(meta["cycle_start"]), int(meta["cycle_days"])
    return [(cs - date.fromisoformat(r)).days / L for r in meta["previous_releases"]]


def _draw_lines(ax, meta: dict, top: float) -> None:
    for c in release_offsets(meta):
        if c < top:
            ax.plot([0, 1], [c, c + 1], color="black", lw=1.2, ls="--", zorder=3)
    if top > 1:
        ax.axhline(1.0, color="black", lw=1.0, ls=":", zorder=3)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, top)


def plot_table(grid: np.ndarray, meta: dict, metric: str, kind: str, cycles: int, path: Path,
               value_range: tuple[float, float] = constants.COLOR_RANGE) -> None:
    """1 枚描く。grid は (ずれ d, 評価日) の値（raw は seed 中央値、smooth・contour はならした値）。"""
    L = int(meta["cycle_days"])
    g = np.ma.masked_invalid(np.asarray(grid, dtype=float)[:cycles * L])
    vmin, vmax = value_range
    fig, ax = plt.subplots(figsize=constants.FIGURE_SIZE)
    if kind == "contour":
        x, y = (np.arange(L) + 0.5) / L, (np.arange(len(g)) + 0.5) / L          # マスの中心
        levels = ticker.MaxNLocator(constants.CONTOUR_LEVELS).tick_values(float(g.min()), float(g.max()))
        im = ax.contourf(x, y, g, levels=levels, cmap=CMAP, vmin=vmin, vmax=vmax)
        lines = ax.contour(x, y, g, levels=levels, colors="0.25", linewidths=0.6)
        ax.clabel(lines, fontsize=7, fmt="%.3g")
    else:
        im = ax.pcolormesh(np.arange(L + 1) / L, np.arange(len(g) + 1) / L, g, cmap=CMAP, vmin=vmin, vmax=vmax,
                           rasterized=True)
        ax.set_facecolor("0.85")                                                  # 値のないマスは灰色
    _draw_lines(ax, meta, float(cycles))
    ax.set_xlabel(X_LABEL)
    ax.set_ylabel(Y_LABEL)
    ax.set_title(f"{meta['project']} {meta['version']}：{metric_label(metric)}（{TABLE_NAME}・{KIND_NOTE[kind]}）", fontsize=10)
    fig.colorbar(im, ax=ax, label=metric_label(metric))
    fig.text(0.01, 0.005, "破線：前のリリースの境目　点線：1 周期（d ＝ 周期の長さ）" if cycles > 1 else "破線：前のリリースの境目", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=constants.PLOT_DPI)
    plt.close(fig)


def plot_version(version_dir: Path, metrics: list[str] | None = None,
                 value_range: tuple[float, float] = constants.COLOR_RANGE) -> list[Path]:
    """1 版の図を <version_dir>/figures/ に描く。ならした値がない指標は raw だけ。描いたファイルの列を返す。"""
    df, meta = result_writer.load_seed_median(version_dir)
    out = []
    for m in (metrics or constants.PLOT_METRICS):
        grids = {"raw": result_writer.to_grid(df, meta, m)}
        sp, _ = smoothing.smooth_paths(version_dir, m)
        if sp.exists():
            grids["smooth"] = grids["contour"] = result_writer.to_grid(pd.read_csv(sp), meta, "fit")
        else:
            logger.info(f"[{meta['project']} {meta['version']}] {m} はならした値がないので、日ごとのマスだけを描きます")
        for kind, g in grids.items():
            if np.isnan(g).all():
                logger.warning(f"[{meta['project']} {meta['version']}] {m} は値が 1 つもないので描きません")
                break
            for cycles, name in ((1, "1cycle"), (constants.DEPTH_CYCLES, f"{constants.DEPTH_CYCLES}cycles")):
                p = Path(version_dir) / "figures" / f"{m}_{kind}_{name}.png"
                plot_table(g, meta, m, kind, cycles, p, value_range)
                out.append(p)
    return out
