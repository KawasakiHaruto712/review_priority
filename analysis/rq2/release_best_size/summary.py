"""集計（design.md §12.4）。日ごとの表から、1 位になった日数と上がり幅を出す。位置ごとのまとめは図を作るときに決める。"""
from __future__ import annotations

import pandas as pd

from analysis.rq2.release_best_size import best, constants


def _one(project: str, version: str, g: pd.DataFrame) -> dict:
    gain = g.loc[g["complete"] == 1, "gain"]
    first, last = best.winners(g).sum(axis=0), best.winners(g, "last").sum(axis=0)
    return {"project": project, "version": version,
            "selected": g["selected"].iloc[0] if g["selected"].nunique() == 1 else "",
            "n_days": int(len(g)), "n_complete": int(len(gain)),
            **{f"first_{s}": int(n) for s, n in zip(constants.SIZES, first)},
            **{f"last_{s}": int(n) for s, n in zip(constants.SIZES, last)},
            "gain_mean": gain.mean(), "gain_median": gain.median(), "gain_q90": gain.quantile(0.9), "gain_max": gain.max()}


def run(daily: pd.DataFrame) -> pd.DataFrame:
    """版ごと・リポジトリごと（version ＝ all）・全体（project ＝ all）の行。"""
    rows = []
    for project, gp in daily.groupby("project", sort=False):
        rows += [_one(project, v, g) for v, g in gp.groupby("version", sort=False)]
        rows.append(_one(project, "all", gp))
    rows.append(_one("all", "all", daily))
    return pd.DataFrame(rows)


def markdown(table: pd.DataFrame, chance: pd.DataFrame) -> str:
    """人が読む集計（数だけ。評価の言葉は書かない）。"""
    s = constants.SIZES
    lines = ["# 評価日ごとに 1 位だった日数 N", "",
             "- 6 通りの N の値がそろう日だけを数える。同着は両方に数えるので、日数の合計は評価日より多いことがある。",
             "- 上がり幅 ＝ その日の最良の N の F1 値 − 代表の N の F1 値。その日の結果を見て選ぶので、運用では選べない上限。", "",
             "| リポジトリ | リリース | 代表 | 日数 | " + " | ".join(s) + " | 上がり幅の中央値 | 平均 | 最大 |",
             "|---|---|---|---|" + "---|" * (len(s) + 3)]
    for _, r in table.iterrows():
        lines.append(f"| {r['project']} | {r['version']} | {r['selected'] or '－'} | {r['n_complete']} / {r['n_days']} | "
                     + " | ".join(str(r[f"first_{x}"]) for x in s)
                     + f" | {r['gain_median']:.4f} | {r['gain_mean']:.4f} | {r['gain_max']:.4f} |")
    lines += ["", "## 偶然と比べた結果（参考）", "",
              "1 位の N が周期の中の位置と関係ないとした場合（連続した日のかたまりを並べ替え）と、偏りの大きさを比べたもの。", "",
              "| リポジトリ | リリース | かたまり | 偏り | 偶然の平均 | 偶然の 95% 点 | p 値 |", "|---|---|---|---|---|---|---|"]
    for _, r in chance.iterrows():
        lines.append(f"| {r['project']} | {r['version']} | {r['block_days']} 日 | {r['observed']:.3f} | {r['chance_mean']:.3f} | "
                     f"{r['chance_95']:.3f} | {r['p_value']:.4f} |")
    return "\n".join(lines) + "\n"
