"""段階 1・段階 2 の比較の表（design.md §9.9）。保存済みの metrics.csv を読むだけで、モデルは回さない。

- 段階 1：従来モデル 6 つと Transformer（チューニングなし）× 特徴量 2 通り。F1 は §9.5 の段階 1 の線
- 段階 2：Transformer のチューニングなしと、6 通りの長さのチューニングあり（selected だけ）。plug-in の F1 と 0.5 の F1
日ごとの値は繰り返しの中央値、まとめは全評価日を等重みにした平均 ± 標準偏差。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from analysis.preliminary.baseline_comparison import constants as C
from analysis.preliminary.baseline_comparison import report
from src.model import variant

logger = logging.getLogger(__name__)

MODEL_NAMES = {"brf": "Balanced RF", "rf": "Random Forest", "xgboost": "XGBoost", "lightgbm": "LightGBM", "gpp": "GPP",
               "multicr": "MULTICR"}
FEATURE_NAMES = {"old14": "従来の 14 個", "selected": "選び直した特徴量"}
GENERAL = "general"
ALL = report.ALL_LABEL


@dataclass(frozen=True)
class Row:
    """表の 1 行。root の下の <project>/<version>/metrics.csv の、window の行の metric を読む。"""
    label: str
    root: Path
    window: str
    metric: str
    transformer: bool


@dataclass(frozen=True)
class Table:
    name: str
    title: str
    rows: list[Row]
    notes: list[str]


def tables(out_root: Path, lw_base: Path, window_labels: list[str]) -> list[Table]:
    lw = {f: variant.subdir(lw_base, variant.POSW, f) for f in C.FEATURE_SETS}
    s1 = [Row(f"{MODEL_NAMES[m]}・{FEATURE_NAMES[f]}", out_root / m / f / "release", C.WINDOW_LABEL, "f1_rule", False)
          for m in C.MODELS for f in C.FEATURE_SETS]
    s1 += [Row(f"Transformer（チューニングなし）・{FEATURE_NAMES[f]}", lw[f], GENERAL, "f1", True) for f in C.FEATURE_SETS]

    def s2(metric):
        return ([Row("チューニングなし", lw["selected"], GENERAL, metric, True)]
                + [Row(f"直近 {w} でチューニング", lw["selected"], w, metric, True) for w in window_labels])

    return [
        Table("stage1_f1", "段階 1：従来モデルと、事前学習した Transformer（チューニングなし）の F1", s1,
              ["正例とする線：確率のモデルと Transformer は 0.5、GPP はその日の点数の上位 K 件、MULTICR は規則の判定。",
               "どのモデルも、データの始まり〜1 つ前のリリースの日の前日で 1 回学習し、そのリリースの全評価日を予測した。"]),
        Table("stage2_f1_plugin", "段階 2：Transformer のチューニングなしとあり。F1（plug-in）", s2("f1_plugin"),
              ["正例とする線は plug-in。0.5 の値は stage2_f1 の表。"]),
        Table("stage2_f1", "段階 2：Transformer のチューニングなしとあり。F1（0.5）", s2("f1"),
              ["正例とする線は 0.5。主な表は plug-in（stage2_f1_plugin）。"]),
    ]


def _load(row: Row, project: str, version: str) -> pd.DataFrame | None:
    df = (report.load_lw if row.transformer else report.load_brf)(row.root, project, version)     # 従来モデルは済んだ版だけ
    return df if df is not None and row.metric in df.columns else None


def collect(table: Table, project: str, versions: list[str]) -> tuple[list[dict], list[str]]:
    """1 リポジトリの全部の行の値と、注。対象の日は、結果のそろった行の全部で値の出ている日（§9.9）。"""
    series: dict[str, dict[str, pd.Series]] = {}
    repeats: dict[str, set[int]] = {}
    notes = []
    for row in table.rows:
        got, n_rep = {}, set()
        for v in versions:
            df = _load(row, project, v)
            if df is None:
                continue
            got[v] = report.daily(df, row.window, row.metric)
            n_rep.add(int(df.loc[df["window"].astype(str) == row.window, "seed"].nunique()))
        lack = [v for v in versions if v not in got or got[v].empty]
        if lack:
            notes.append(f"{project}・{row.label}：結果がそろっていない（{', '.join(lack)}）ので空にした")
        else:
            series[row.label], repeats[row.label] = got, n_rep
    if not series:
        return [], notes
    odd = {k: sorted(v) for k, v in repeats.items() if v != {5}}
    if odd:
        notes.append(f"{project}：繰り返しが 5 回でない行がある（{odd}）")
    common, union = {}, {}
    for v in versions:
        idx = [set(s[v].index) for s in series.values()]
        common[v], union[v] = sorted(set.intersection(*idx)), set.union(*idx)
    out = []
    for label, per_v in series.items():
        parts = {v: per_v[v].loc[common[v]] for v in versions}
        for v, x in [*parts.items(), (ALL, pd.concat(list(parts.values()), ignore_index=True))]:
            mean, std = report._stats(x)
            vs = versions if v == ALL else [v]
            out.append({"row": label, "project": project, "version": v, "mean": mean, "std": std, "n_days": len(x),
                        "n_excluded": sum(len(union[k]) - len(common[k]) for k in vs)})
    return out, notes


def markdown(table: Table, df: pd.DataFrame, projects: list[str], notes: list[str]) -> str:
    a = df[df["version"] == ALL]
    lines = [f"## {table.title}（全評価日の平均 ± 標準偏差）", "", "| | " + " | ".join(projects) + " |",
             "|---|" + "---|" * len(projects)]
    best = a.groupby("project")["mean"].max()
    for row in table.rows:
        cells = []
        for p in projects:
            hit = a[(a["project"] == p) & (a["row"] == row.label)]
            t = report._fmt(hit["mean"].iloc[0], hit["std"].iloc[0]) if len(hit) else ""
            cells.append(f"**{t}**" if t and hit["mean"].iloc[0] == best[p] else t)
        lines.append(f"| {row.label} | " + " | ".join(cells) + " |")
    lines += ["", *[f"- {n}" for n in table.notes],
              "- 日ごとの値は 5 回の繰り返しの中央値。各列の最良を太字にした。",
              "- 対象の日は、結果のそろった行の全部で値の出ている日だけ："]
    for p in projects:
        hit = a[a["project"] == p]
        if len(hit):
            lines.append(f"  - {p}：{int(hit['n_days'].iloc[0])} 日（除いた日 {int(hit['n_excluded'].iloc[0])} 日）")
    if notes:
        lines += ["- 注："] + [f"  - {n}" for n in notes]
    return "\n".join(lines) + "\n"


def run_stages(projects: list[str], *, out_root: Path, lw_base: Path, versions_for, window_labels: list[str]) -> list[Path]:
    """段階 1・段階 2 の表を report/ に書く。結果が 1 つもない表は書かずに知らせる。"""
    written = []
    d = out_root / "report"
    for table in tables(out_root, lw_base, window_labels):
        rows, notes = [], []
        for p in projects:
            r, n = collect(table, p, list(versions_for(p)))
            rows += r
            notes += n
        if not rows:
            logger.warning(f"[{table.name}] 結果のそろった行が 1 つもないので、表は書きません")
            continue
        for n in notes:
            logger.warning(f"[{table.name}] {n}")
        df = pd.DataFrame(rows)
        d.mkdir(parents=True, exist_ok=True)
        df.to_csv(d / f"{table.name}.csv", index=False)
        (d / f"{table.name}.md").write_text(markdown(table, df, projects, notes), encoding="utf-8")
        written += [d / f"{table.name}.csv", d / f"{table.name}.md"]
        logger.info(f"[{table.name}] 書いた：{d}")
    return written
