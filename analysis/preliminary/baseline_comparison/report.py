"""② 従来研究のモデルと ④ Set Transformer を、同じ評価日・同じ指標で並べた表と図を出す（design.md §8）。

保存済みの metrics.csv を読むだけで、モデルは回さない。結果が足りないリポジトリ・版は止めずに空にして知らせる。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.preliminary_analysis.baseline_comparison import constants as C

logger = logging.getLogger(__name__)

DEFAULT_METRICS = ["f1_plugin", "auc", "map", "recall@pos"]
METRIC_NAMES = {"f1_plugin": "F1（plug-in）", "auc": "AUC", "map": "平均適合率", "recall@pos": "recall@pos"}
ALL_LABEL = "全体"

ROW_BRF = "② Balanced RF（毎日作り直す）"
ROW_TF = "④ Set Transformer（選んだ窓長）"
ROW_GEN = "④ 調整なし（汎用ヘッド）"
ROW_TF_SEED0 = "④ Set Transformer（選んだ窓長・seed 0 だけ）"
MD_ROWS = [ROW_BRF, ROW_TF, ROW_GEN]               # Markdown に載せる行（design.md §8.2・§8.6）


def row_window(label: str) -> str:
    return f"④ Set Transformer（窓長 {label}）"


# ── 読み込み ─────────────────────────────────────────────

def selected_windows(projects: list[str]) -> dict[str, int | None]:
    """④ の窓長（日）：手で書いた WINDOW_DAYS_POSW があればそれ、なければ selected_window.json（精度の表と同じ決まり。§8.2）。"""
    from src.analysis.preliminary_analysis.concept_drift_detection.utils import constants as cdd
    sel = cdd.selected_window_posw()
    return {p: (cdd.WINDOW_DAYS_POSW.get(p) or sel.get(p)) for p in projects}


def load_brf(root: Path, project: str, version: str) -> pd.DataFrame | None:
    """② の metrics.csv。版の全評価日が済んでいなければ None（§8.6）。"""
    d = Path(root) / project / version
    meta_p, m_p = d / C.RUN_META_FILE, d / C.METRICS_FILE
    if not meta_p.exists() or not m_p.exists():
        return None
    if not json.loads(meta_p.read_text(encoding="utf-8")).get("complete"):
        return None
    return pd.read_csv(m_p, dtype={"day": str, "window": str})


def load_lw(root: Path, project: str, version: str) -> pd.DataFrame | None:
    p = Path(root) / project / version / "metrics.csv"
    return pd.read_csv(p, dtype={"day": str, "window": str}) if p.exists() else None


def daily(df: pd.DataFrame | None, window: str, metric: str, seed: int | None = None) -> pd.Series:
    """{日 -> 値}：その窓の欠けていない行の、日ごとの seed の中央値（§8.3）。"""
    if df is None or metric not in df.columns:
        return pd.Series(dtype=float)
    d = df[(df["window"].astype(str) == window) & (df["missing"] == 0)]
    if seed is not None:
        d = d[d["seed"] == seed]
    d = d.dropna(subset=[metric])
    return d.groupby("day")[metric].median()


# ── 集計 ─────────────────────────────────────────────────

def collect(project: str, versions: list[str], metric: str, brf_root: Path, lw_root: Path,
            sel_label: str | None, window_labels: list[str]) -> tuple[dict[str, dict[str, pd.Series]], list[str]]:
    """{行の名前 -> {版 -> 日ごとの値}} と、足りなかった版の説明の一覧。"""
    rows: dict[str, dict[str, pd.Series]] = {}
    notes: list[str] = []
    for v in versions:
        brf = load_brf(brf_root, project, v)
        lw = load_lw(lw_root, project, v)
        if brf is None:
            notes.append(f"{project} {v}：② の結果がまだそろっていない")
        if lw is None:
            notes.append(f"{project} {v}：④ の結果が無い")
        if brf is None or lw is None:
            continue
        rows.setdefault(ROW_BRF, {})[v] = daily(brf, C.WINDOW_LABEL, metric)
        rows.setdefault(ROW_GEN, {})[v] = daily(lw, "general", metric)
        for lab in window_labels:
            rows.setdefault(row_window(lab), {})[v] = daily(lw, lab, metric)
        if sel_label is not None:
            rows.setdefault(ROW_TF, {})[v] = daily(lw, sel_label, metric)
            rows.setdefault(ROW_TF_SEED0, {})[v] = daily(lw, sel_label, metric, seed=0)
    if sel_label is None:
        notes.append(f"{project}：④ の窓長が決まっていない（lookback_window --mode select の後に回す）")
    return rows, notes


def _pair(a: pd.Series, b: pd.Series) -> tuple[pd.Series, pd.Series, int]:
    """両方で値の出ている日だけにそろえる（§8.3）。返す 3 つ目は片方だけの日の数。"""
    common = a.index.intersection(b.index)
    return a.loc[common], b.loc[common], len(a.index.symmetric_difference(b.index))


def _stats(s: pd.Series) -> tuple[float, float]:
    if len(s) == 0:
        return np.nan, np.nan
    return float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else np.nan


def summarize(project: str, rows: dict[str, dict[str, pd.Series]]) -> list[dict]:
    """行 ×（版・全体）ごとの平均・標準偏差・日数・欠けた日数。② は ④（選んだ窓長）との共通の日、ほかの行は ② との共通の日（§8.3）。"""
    out = []
    brf = rows.get(ROW_BRF, {})
    partner = rows.get(ROW_TF, {})
    for name, per_v in rows.items():
        vals_all, miss_all = [], 0
        for v, s in per_v.items():
            if v not in brf:
                continue
            if name == ROW_BRF:
                if v not in partner:
                    continue
                x, _, miss = _pair(s, partner[v])
            else:
                x, _, miss = _pair(s, brf[v])
            mean, std = _stats(x)
            out.append({"row": name, "project": project, "version": v, "mean": mean, "std": std,
                        "n_days": len(x), "n_missing": miss})
            vals_all.append(x.reset_index(drop=True))
            miss_all += miss
        if vals_all:                                      # 全評価日を等重み（版の境目の日は両方の版に入る。lookback_window の Ave と同じ）
            x = pd.concat(vals_all, ignore_index=True)
            mean, std = _stats(x)
            out.append({"row": name, "project": project, "version": ALL_LABEL, "mean": mean, "std": std,
                        "n_days": len(x), "n_missing": miss_all})
    return out


def winloss(project: str, rows: dict[str, dict[str, pd.Series]], lower_is_better: bool) -> list[dict]:
    """共通の日ごとに ④（選んだ窓長）と ② を比べた勝ち負け（§8.5。同じ値は「同じ」）。"""
    brf, tf = rows.get(ROW_BRF, {}), rows.get(ROW_TF, {})
    out, total = [], np.zeros(3, dtype=int)
    for v in brf:
        if v not in tf:
            continue
        a, b, _ = _pair(tf[v], brf[v])
        diff = (b - a) if lower_is_better else (a - b)
        c = np.array([(diff > 0).sum(), (diff < 0).sum(), (diff == 0).sum()], dtype=int)
        total += c
        out.append(_wl_row(project, v, c))
    if out:
        out.append(_wl_row(project, ALL_LABEL, total))
    return out


def _wl_row(project: str, version: str, c: np.ndarray) -> dict:
    n = int(c.sum())
    pct = (lambda k: 100.0 * k / n) if n else (lambda k: np.nan)
    return {"project": project, "version": version, "n_days": n, "tf_wins": int(c[0]), "brf_wins": int(c[1]), "ties": int(c[2]),
            "tf_wins_pct": pct(c[0]), "brf_wins_pct": pct(c[1]), "ties_pct": pct(c[2])}


# ── 書き出し ─────────────────────────────────────────────

def _fmt(mean: float, std: float) -> str:
    if pd.isna(mean):
        return ""
    return f"{mean:.3f} ± {std:.3f}" if not pd.isna(std) else f"{mean:.3f}"


def compare_markdown(df: pd.DataFrame, metric: str, projects: list[str], sel: dict, notes: list[str],
                     lower_is_better: bool) -> str:
    a = df[df["version"] == ALL_LABEL]
    lines = [f"## {METRIC_NAMES.get(metric, metric)}：② 従来研究のモデルと ④ Set Transformer（全評価日の平均 ± 標準偏差）", "",
             "| | " + " | ".join(projects) + " |", "|---|" + "---|" * len(projects)]
    best = {}
    for p in projects:
        col = a[(a["project"] == p) & (a["row"].isin(MD_ROWS))].dropna(subset=["mean"])
        if len(col):
            best[p] = col["mean"].min() if lower_is_better else col["mean"].max()
    for r in MD_ROWS:
        cells = []
        for p in projects:
            hit = a[(a["project"] == p) & (a["row"] == r)]
            if hit.empty or pd.isna(hit["mean"].iloc[0]):
                cells.append("")
                continue
            m, s = hit["mean"].iloc[0], hit["std"].iloc[0]
            t = _fmt(m, s)
            cells.append(f"**{t}**" if p in best and np.isclose(m, best[p]) else t)
        lines.append(f"| {r} | " + " | ".join(cells) + " |")
    lines += ["", "- 評価日の数（② と ④ の両方で値の出ている日）："]
    for p in projects:
        hit = a[(a["project"] == p) & (a["row"] == ROW_TF)]
        lab = sel.get(p)
        lines.append(f"  - {p}：{int(hit['n_days'].iloc[0]) if len(hit) else 0} 日（片方だけの日 "
                     f"{int(hit['n_missing'].iloc[0]) if len(hit) else 0} 日）・④ の窓長 {lab or '未決'}")
    lines += ["- 日ごとの値：④ は seed 5 つの中央値、② は seed 1 つ（0）の値。② と同じく seed 1 つにそろえた ④ の値は CSV の「seed 0 だけ」の行。",
              "- ④ の窓長は、同じ評価日の F1（plug-in）の平均で選んでいるので、④ にわずかに有利（限界）。ほかの窓長の値は CSV にある。",
              "- 汎用ヘッドの行は、② と汎用ヘッドの両方で値の出ている日で計算した。各列の最良を太字にした。"]
    if metric == "f1_plugin":
        lines.append("- plug-in の F1 は確率のずれに左右される（Balanced RF も ④ の重みあり版も確率が正例寄り）。AUC・平均適合率・recall@pos と並べて読む。")
    if notes:
        lines += ["- 足りない結果（その分は表に入れていない）："] + [f"  - {n}" for n in notes]
    return "\n".join(lines) + "\n"


def winloss_markdown(df: pd.DataFrame, metric: str, projects: list[str]) -> str:
    a = df[df["version"] == ALL_LABEL].set_index("project")
    lines = [f"## {METRIC_NAMES.get(metric, metric)}：日ごとの勝ち負け（④ 選んだ窓長 と ② Balanced RF。全評価日）", "",
             "| | 日数 | ④ が上 | ② が上 | 同じ |", "|---|---|---|---|---|"]
    for p in projects:
        if p not in a.index:
            lines.append(f"| {p} | | | | |")
            continue
        r = a.loc[p]
        lines.append(f"| {p} | {int(r['n_days'])} | {int(r['tf_wins'])}（{r['tf_wins_pct']:.1f}%） | "
                     f"{int(r['brf_wins'])}（{r['brf_wins_pct']:.1f}%） | {int(r['ties'])}（{r['ties_pct']:.1f}%） |")
    lines += ["", "- 検定はしていない。版ごとの数は CSV にある。"]
    return "\n".join(lines) + "\n"


def plot_project(project: str, rows: dict[str, dict[str, pd.Series]], metric: str, out: Path, smooth: int) -> Path | None:
    """横軸 ＝ 評価日、縦軸 ＝ 指標。② と ④ の 2 本。版の境目に縦の破線（§8.7）。薄い線が日ごと、濃い線が smooth 日の移動平均。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.analysis.preliminary_analysis.lookback_window.visualization._fonts import configure_japanese_font
    brf, tf = rows.get(ROW_BRF, {}), rows.get(ROW_TF, {})
    vs = [v for v in brf if v in tf]
    if not vs:
        return None
    configure_japanese_font()
    fig, ax = plt.subplots(figsize=(14, 4.5))
    for name, per_v, color in [(ROW_BRF, brf, "tab:gray"), (ROW_TF, tf, "tab:blue")]:
        for i, v in enumerate(vs):
            a, b, _ = _pair(per_v[v], (tf if name == ROW_BRF else brf)[v])
            s = a.sort_index()
            x = pd.to_datetime(s.index)
            ax.plot(x, s.values, color=color, alpha=0.25, linewidth=0.8)
            ax.plot(x, s.rolling(smooth, min_periods=1).mean().values, color=color, linewidth=1.8,
                    label=name if i == 0 else None)
    for v in vs[1:]:
        start = pd.to_datetime(min(brf[v].index.min(), tf[v].index.min()))
        ax.axvline(start, color="black", linestyle="--", linewidth=0.8)
    for v in vs:
        mid = pd.to_datetime(pd.Series(brf[v].index)).sort_values()
        if len(mid):
            ax.text(mid.iloc[len(mid) // 2], 1.01, v, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel(METRIC_NAMES.get(metric, metric))
    ax.set_title(f"{project}：{METRIC_NAMES.get(metric, metric)}（薄い線は日ごと、濃い線は {smooth} 日の移動平均）", pad=18)
    ax.legend(loc="lower left", fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def run_report(projects: list[str], metrics: list[str], *, brf_root: Path, lw_root: Path, out_root: Path,
               versions_for, window_labels: dict[int, str], lower_is_better: set[str],
               sel_days: dict[str, int | None] | None = None, smooth: int = 7) -> dict[str, list[Path]]:
    """表（compare・winloss の CSV と Markdown）と図を書く。返す値は {指標 -> 書いたファイル}。"""
    sel_days = sel_days if sel_days is not None else selected_windows(projects)
    sel = {p: (window_labels.get(int(d)) if d else None) for p, d in sel_days.items()}
    out_root.mkdir(parents=True, exist_ok=True)
    written: dict[str, list[Path]] = {}
    for metric in metrics:
        lib = metric in lower_is_better
        comp, wl, notes = [], [], []
        for p in projects:
            rows, n = collect(p, list(versions_for(p)), metric, brf_root, lw_root, sel.get(p), list(window_labels.values()))
            notes += n
            comp += summarize(p, rows)
            wl += winloss(p, rows, lib)
            fig = plot_project(p, rows, metric, out_root / "figures" / f"{p}_{metric}.png", smooth)
            if fig:
                written.setdefault(metric, []).append(fig)
        cdf = pd.DataFrame(comp, columns=["row", "project", "version", "mean", "std", "n_days", "n_missing"])
        wdf = pd.DataFrame(wl, columns=["project", "version", "n_days", "tf_wins", "brf_wins", "ties",
                                        "tf_wins_pct", "brf_wins_pct", "ties_pct"])
        files = {f"compare_{metric}.csv": cdf, f"winloss_{metric}.csv": wdf}
        for name, df in files.items():
            df.to_csv(out_root / name, index=False)
        (out_root / f"compare_{metric}.md").write_text(compare_markdown(cdf, metric, projects, sel, notes, lib), encoding="utf-8")
        (out_root / f"winloss_{metric}.md").write_text(winloss_markdown(wdf, metric, projects), encoding="utf-8")
        written.setdefault(metric, []).extend(out_root / n for n in
                                              [*files, f"compare_{metric}.md", f"winloss_{metric}.md"])
        for n in dict.fromkeys(notes):
            logger.warning(f"[{metric}] {n}")
        logger.info(f"[{metric}] 書いた：{out_root}（compare_{metric}.*・winloss_{metric}.*・figures/）")
    return written
