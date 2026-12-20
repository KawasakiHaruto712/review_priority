"""寄与度プロファイルの作図（design.md §9.4）。

2 種類をペアで出す。
  個別セル図   (距離, 位置) の組 1 つを 1 枚の横向き発散棒グラフにする
  格子一覧     その個別セル図を距離の行ごと・位置の列ごとに格子状に並べる（集約はしない）

棒は中央 0 の左右振り分けで、~~15 次元すべてを `FEATURE_NAMES` の定義順に並べる~~。
2026-10-18 改めた：セルごとに、評価日を通した寄与の絶対値の平均で上位 PLOT_TOP_N 件（既定 10）を選び、順位の順に上から並べる（§9.4.3）。
格子一覧も各パネルがそのセルの上位なので、特徴量名はすべてのパネルに書く（§9.4.6）。
軸はプロジェクト × 系列ごとに共通（§9.4.5）。
"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # 画面を持たない環境で描くため
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis.preliminary_analysis.concept_drift_cause.utils import constants
from src.analysis.preliminary_analysis.lookback_window.visualization._fonts import configure_japanese_font

logger = logging.getLogger(__name__)

POS_COLOR = "#4C72B0"    # 正（右）
NEG_COLOR = "#C44E52"    # 負（左）
SERIES_LABEL = {"diff": "差分（probe − 汎用）", "probe": "probe", "general": "汎用ヘッド"}
GROUP_LABEL = {"pos": "正例", "neg": "負例"}


def _row(stats: pd.DataFrame, distance, position) -> pd.Series | None:
    """そのセルの行を取り出す（無ければ None）。"""
    s = stats[(stats["distance"].astype(str) == str(distance)) & (stats["position"] == position)]
    return None if s.empty else s.iloc[0]


def top_features(row: pd.Series, top_n: int | None = None) -> list[str]:
    """そのセルで図に並べる特徴量（§9.4.3）：評価日を通した寄与の絶対値の平均（<特徴量>_absmean）の大きい順に上位 top_n 件。

    _absmean がない行（古い形の表）は |平均| で代える。同じ値は特徴量の並びの順。top_n が None なら全特徴量。
    """
    top_n = constants.PLOT_TOP_N if top_n is None else top_n
    names = row_features(row)
    score = [abs(float(row.get(f + "_absmean", abs(float(row[f]))))) for f in names]
    order = sorted(range(len(names)), key=lambda k: (-np.nan_to_num(score[k], nan=-1.0), k))
    if top_n is not None:
        order = order[:top_n]
    return [names[k] for k in order]


def row_features(row: pd.Series) -> list[str]:
    """セルの表の行にある特徴量（<特徴量> と <特徴量>_std の両方がある列。表の並びのまま）。
    profiles.cell_stats の表と抽出の表のどちらにも _std がある。
    特徴量はリポジトリごとに違うので、決まった一覧を使わない（pretrained_encoders/design.md §16.4。2026-12-16）。"""
    cols = {str(c) for c in row.index}
    return [str(c)[: -len("_std")] for c in row.index
            if str(c).endswith("_std") and str(c)[: -len("_std")] in cols]


def _draw_bars(ax, row: pd.Series, lim: float, *, show_labels: bool,
               show_error_bars: bool, show_values: bool, label_fontsize: float = 8) -> None:
    """1 つのセルの棒を ax に描く。row が None のときは呼ばない。

    並べるのはそのセルの上位 PLOT_TOP_N 件で、順位の順に上から（§9.4.3。2026-10-18 改めた）。
    """
    names = top_features(row)
    y = np.arange(len(names))[::-1]                  # 上から順位の順に並べる
    mean = np.array([row[f] for f in names], dtype=float)
    std = np.array([row.get(f + "_std", np.nan) for f in names], dtype=float)
    std = np.nan_to_num(std, nan=0.0)
    colors = [POS_COLOR if v >= 0 else NEG_COLOR for v in mean]

    ax.barh(y, mean, color=colors, height=0.68,
            xerr=std if show_error_bars else None,
            error_kw=dict(ecolor="#555555", elinewidth=0.8, capsize=2) if show_error_bars else None)
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.7, len(names) - 0.3)

    if show_labels:
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=label_fontsize)
    else:
        ax.set_yticks([])

    # 軸をはみ出した棒は端で切れるので、その先に続いていることを矢印で示す（§9.4.5）。
    # 端は「|平均| ＋ 標準偏差」の 95 パーセンタイルなので、平均が枠外に出る棒が必ず一定数ある。
    # 棒と同じ色で棒の上に置くと隠れるので、**枠の外側**に出す
    for yi, m, c in zip(y, mean, colors):
        if abs(m) > lim:
            ax.plot(np.sign(m) * lim * 1.03, yi, marker=">" if m > 0 else "<",
                    color=c, markersize=7, clip_on=False, linestyle="none",
                    markeredgecolor="white", markeredgewidth=0.5)

    if show_values:
        # **常に右端の外側**に揃える。棒の向きに合わせて左右に振ると目が行き来して読みにくい。
        for yi, m, s in zip(y, mean, std):
            ax.text(lim * 1.09, yi, f"{m:+.2f} (±{s:.2f})",   # はみ出し矢印の分だけ外にずらす
                    va="center", ha="left", fontsize=7, color="#333333", clip_on=False)


def _empty_panel(ax, note: str = "データなし") -> None:
    """空のセル（評価できる日が 1 日も無い）。枠は残して中身だけ「データなし」にする。"""
    ax.set_xticks([]); ax.set_yticks([])
    ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center",
            fontsize=9, color="#888888")
    for sp in ax.spines.values():
        sp.set_color("#cccccc")


def _acc_text(info) -> str:
    """精度の表記：recall@pos を先に、AUC を後に（design.md §9.4.7。2026-10-21）。値がなければ「—」。"""
    def f(key):
        v = info.get(key, np.nan) if info is not None else np.nan
        return "—" if v is None or not np.isfinite(v) else f"{v:.3f}"
    return f"recall@pos={f('recall_pos')}  AUC={f('auc')}"


def disp_position(p, n_cols: int) -> int:
    """保存物の評価時期 p を図の番号 p' ＝ (列の数 − 1) − p にする（図は p0 ＝ リリース初期。design.md §11.8。2026-10-24）。"""
    return int(n_cols) - 1 - int(p)


def position_text(p, n_cols: int) -> str:
    """図に書く評価時期（例「p0（初期）」。3 列のときだけ時期を添える）。p は保存物の番号。"""
    q = disp_position(p, n_cols)
    names = constants.PHASE_NAMES
    return f"p{q}（{names[q]}）" if int(n_cols) == len(names) else f"p{q}"


def _title(project, version, series, group, distance=None, position=None,
           info: pd.Series | None = None, row_label: str = "時間的な距離 d", n_cols: int = 3) -> str:
    """~~距離・位置~~ 2026-10-21 改めた：行は row_label（RQ1「時期のずれ」・RQ2「特徴のずれ」）、列は「評価時期」。
    2026-10-24 改めた（§11.8）：行は論文の言葉（時間的な距離 d／特徴空間上の距離 d）、評価時期は図の番号（p0 ＝ 初期）。"""
    cell = []
    if distance is not None:
        cell.append(f"{row_label}{distance}")
    if position is not None:
        cell.append(f"評価時期 {position_text(position, n_cols)}")
    head = (f"{project} {version}  {' × '.join(cell)}  "
            f"{SERIES_LABEL.get(series, series)} / {GROUP_LABEL.get(group, group)}")
    if info is None:
        return head
    nd = info.get("n_days", np.nan)
    nc = info.get("n_changes", np.nan)
    label = "正例" if group == "pos" else "負例"
    return (f"{head}\n{_acc_text(info)}  評価日数={nd:.0f}  "
            f"1日あたり{label}Change数={nc:.1f}")


def plot_cell(stats, info, project, version, series, group, distance, position,
              lim: float, out_path: Path, row_label: str = "時間的な距離 d", n_cols: int = 3) -> bool:
    """個別セル図を 1 枚描く（§9.4.2）。描けたら True。"""
    row = _row(stats, distance, position)
    if row is None:
        return False
    irow = _row(info, distance, position)
    # 数値を出すときは右側に専用の余白を作る（棒と重ならないよう軸の外に置くため）
    width = 9.2 if constants.PLOT_SHOW_VALUES else 7.2
    fig, ax = plt.subplots(figsize=(width, 4.6))
    _draw_bars(ax, row, lim, show_labels=True,
               show_error_bars=constants.PLOT_SHOW_ERROR_BARS,
               show_values=constants.PLOT_SHOW_VALUES)
    merged = row if irow is None else pd.concat([row, irow.drop(labels=["distance", "position"],
                                                               errors="ignore")])
    ax.set_title(_title(project, version, series, group, distance, position, merged, row_label, n_cols), fontsize=9)
    ax.set_xlabel("平均 IG（左＝優先度を下げる / 右＝上げる）", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    if constants.PLOT_SHOW_VALUES:
        fig.subplots_adjust(right=0.78)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=constants.PLOT_DPI)
    plt.close(fig)
    return True


def plot_grid(stats, info, project, version, series, group, *, fixed: str, fixed_value,
              panel_values: list, lim: float, out_path: Path, row_label: str = "時間的な距離 d",
              n_cols: int = 3) -> bool:
    """格子一覧を 1 枚描く（§9.4.6）。

    fixed が "distance" なら距離を固定して位置を並べ、"position" なら逆。
    評価時期は保存物の番号で受け取り、図の番号（p0 ＝ 初期）で書く。並べる順は呼ぶ側が決める（§11.8。2026-10-24）。
    中身は個別セル図と同じで、**集約はしない**。ばらつきは描かない（§9.4.4）。
    """
    n = len(panel_values)
    if n == 0:
        return False
    rows, cols = constants.grid_shape(n)
    # 見出しが 2 行になるぶん、パネルの高さを少し広げる
    fig, axes = plt.subplots(rows, cols, figsize=(3.1 * cols, 3.1 * rows), squeeze=False)

    for i, v in enumerate(panel_values):
        ax = axes[i // cols][i % cols]
        d, p = (fixed_value, v) if fixed == "distance" else (v, fixed_value)
        row = _row(stats, d, p)
        # 特徴量名は ~~各行の左端パネルにのみ~~ すべてのパネルに書く（パネルごとに上位が違うため。§9.4.6。2026-10-18 改めた）
        if row is None:
            _empty_panel(ax)
        else:
            _draw_bars(ax, row, lim, show_labels=True, label_fontsize=5,
                       show_error_bars=False, show_values=False)
            ax.tick_params(axis="x", labelsize=6)
        # パネル見出しは 2 行（§9.4.7）。セルの規模が不揃いなので、AUC だけだと
        # 「1 日・正例 1 件のセル」と「7 日・14 件のセル」を同列に比べてしまう（glance で 14 倍の開き）。
        irow = _row(info, d, p)
        head = f"評価時期 {position_text(v, n_cols)}" if fixed == "distance" else f"{row_label}{v}"
        if irow is not None:
            head += f"  {_acc_text(irow)}"
        label = "正例" if group == "pos" else "負例"
        nd = row["n_days"] if row is not None and "n_days" in row else np.nan
        nc = irow.get("n_changes", np.nan) if irow is not None else np.nan
        scale = (f"{nd:.0f}日 / {label}{nc:.1f}件"
                 if np.isfinite(nd) and np.isfinite(nc) else "—")
        ax.set_title(f"{head}\n{scale}", fontsize=7)

    # 余った枠は消す（枠を確保するのは対象セルだけ）
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")

    label = f"{row_label}{fixed_value}" if fixed == "distance" else f"評価時期 {position_text(fixed_value, n_cols)}"
    fig.suptitle(f"{project} {version}  {label} の一覧  "
                 f"{SERIES_LABEL.get(series, series)} / {GROUP_LABEL.get(group, group)}",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=constants.PLOT_DPI)
    plt.close(fig)
    return True


def configure() -> None:
    """日本語フォントを設定する（豆腐対策）。"""
    configure_japanese_font()
