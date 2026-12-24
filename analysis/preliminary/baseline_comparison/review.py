"""見返し用の表：どの Change が当たり、どれが外れたか（design.md §9.13）。

保存済みの predictions.csv.gz を読むだけで、モデルは回さない。判定は比較の表の F1 と同じ線で 1 回ごとに出し、
outcome（TP・FN・FP・TN）は、その日の F1 が繰り返しの中央値だった回のものを使う。
"""
from __future__ import annotations

import itertools
import json
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.preliminary.baseline_comparison import constants as C
from analysis.preliminary.baseline_comparison import rules
from analysis.preliminary.baseline_comparison.release import read_predictions
from src.model import variant

logger = logging.getLogger(__name__)

KEYS = ["day", "change_id"]
FIELDS = ["n_pos_pred", "outcome", "seed", "score", "rank"]
OUTCOMES = ["TP", "FN", "FP", "TN"]
HIT = ("TP", "TN")


class LabelMismatchError(RuntimeError):
    """同じ日・同じ Change の正解（y_true）が、モデルの間で食い違う。"""


@dataclass(frozen=True)
class Source:
    """表に並べる 1 つのモデル（線の引き方まで決めたもの）。"""
    name: str
    path: Path          # predictions.csv.gz
    window: str
    rule: str
    k: int | None = None


def sources(out_root: Path, lw_base: Path, project: str, version: str, window_labels: list[str]) -> tuple[list[Source], list[str]]:
    """結果のあるモデルの一覧と、結果のないモデルの名前。並びは比較の表と同じ。"""
    found, lacking = [], []
    for m in C.MODELS:
        for f in C.FEATURE_SETS:
            d = out_root / m / f / "release" / project / version
            meta = json.loads((d / C.RUN_META_FILE).read_text(encoding="utf-8")) if (d / C.RUN_META_FILE).exists() else {}
            if meta.get("complete") and (d / C.PREDICTIONS_FILE).exists():
                found.append(Source(f"{m}_{f}", d / C.PREDICTIONS_FILE, C.WINDOW_LABEL, rules.RULE_OF_MODEL[m], meta.get("rule_k")))
            else:
                lacking.append(f"{m}_{f}")
    for f, windows in (("old14", ["general"]), ("selected", ["general", *window_labels])):
        path = variant.subdir(lw_base, variant.POSW, f) / project / version / "predictions.csv.gz"
        for w in windows:
            for suffix, rule in (("05", rules.THRESHOLD), ("plugin", rules.PLUGIN)):
                name = f"transformer_{f}_{w}_{suffix}"
                if path.exists():
                    found.append(Source(name, path, w, rule))
                else:
                    lacking.append(name)
    return found, lacking


def median_run(f1: list[float], seeds: list[int]) -> int:
    """F1 が中央値だった回の位置。同じ値なら番号の小さい回。回数が偶数なら、中央値に最も近い回。"""
    gap = np.abs(np.asarray(f1) - np.median(f1))
    near = np.flatnonzero(np.isclose(gap, gap.min(), rtol=0, atol=1e-12))
    return int(min(near, key=lambda i: seeds[i]))


def outcomes_of(y: np.ndarray, positive: np.ndarray) -> np.ndarray:
    return np.where(y, np.where(positive, "TP", "FN"), np.where(positive, "FP", "TN"))


def judge_source(pred: pd.DataFrame, src: Source) -> pd.DataFrame:
    """1 つのモデルの、日 × Change の判定。pred はその window の行だけ（行の並びは予測したときのまま）。"""
    parts = []
    for day, g in pred.groupby("day", sort=True, observed=True):
        runs = []
        for seed, r in g.groupby("seed", sort=True):
            y = r["y_true"].to_numpy() == 1.0
            pos = rules.judge(src.rule, r["score"].to_numpy(), src.k)
            runs.append((int(seed), r["change_id"].to_numpy(), y, r["score"].to_numpy(), pos, rules.scores_of(y, pos)["f1_rule"]))
        ids = runs[0][1]
        if any(not np.array_equal(ids, x[1]) or not np.array_equal(runs[0][2], x[2]) for x in runs):
            raise LabelMismatchError(f"{src.name} {day}：繰り返しの間で、Change か正解が違います（{src.path}）")
        seed, _, y, score, pos, _f1 = runs[median_run([x[5] for x in runs], [x[0] for x in runs])]
        rank = np.empty(len(score), dtype=float)
        rank[rules.order_of(score)] = np.arange(1, len(score) + 1)
        blank = src.rule == rules.LABEL                     # 判定だけのモデル（multicr）は点数も順位もない
        parts.append(pd.DataFrame({"day": day, "change_id": ids, "y_true": y.astype(np.int8),
                                   "n_pos_pred": np.sum([x[4] for x in runs], axis=0), "outcome": outcomes_of(y, pos),
                                   "seed": seed, "score": np.nan if blank else score, "rank": np.nan if blank else rank}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*KEYS, "y_true", *FIELDS])


def build(found: list[Source], lacking: list[str]) -> pd.DataFrame:
    """全モデルを横に並べた表（1 行 ＝ 評価日 × Change）。"""
    merged: dict[str, pd.Series] = {}
    truth: pd.Series | None = None
    for path, group in itertools.groupby(found, key=lambda s: s.path):        # 同じファイルは 1 回だけ読む
        pred = read_predictions(path)
        by_window = dict(tuple(pred.groupby("window", observed=True)))
        for src in group:
            if src.window not in by_window:
                logger.warning(f"{src.name}：予測に {src.window} の行がありません（{path}）")
                lacking = [*lacking, src.name]
                continue
            t = judge_source(by_window[src.window], src).set_index(KEYS)
            y = t["y_true"]
            if truth is None:
                truth = y
            else:
                both = truth.index.intersection(y.index)
                bad = both[truth.loc[both].to_numpy() != y.loc[both].to_numpy()]
                if len(bad):
                    raise LabelMismatchError(f"{src.name}：正解がほかのモデルと {len(bad)} 件違います（例 {list(bad[:3])}）")
                if len(both) != len(truth) or len(both) != len(y):
                    logger.warning(f"{src.name}：予測した Change がほかのモデルと違います（共通 {len(both):,}・これまで {len(truth):,}・"
                                   f"このモデル {len(y):,}）。ない所は空にします")
                    truth = pd.concat([truth, y.loc[y.index.difference(truth.index)]])
            for c in FIELDS:
                merged[f"{src.name}__{c}"] = t[c]
    if truth is None:
        return pd.DataFrame(columns=[*KEYS, "y_true", "n_open"])
    truth = truth.sort_index()
    out = pd.DataFrame({"y_true": truth})
    out["n_open"] = out.groupby(level="day", observed=True)["y_true"].transform("size")
    wide = {c: s.reindex(out.index) for c, s in merged.items()}
    for name in lacking:
        wide.update({f"{name}__{c}": pd.Series(np.nan, index=out.index) for c in FIELDS})
    out = pd.concat([out, pd.DataFrame(wide, index=out.index)], axis=1)
    for c in out.columns:                                   # 回数・番号・順位は整数で書く（空は空のまま）
        if c.rsplit("__", 1)[-1] in ("n_pos_pred", "seed", "rank"):
            out[c] = out[c].astype("Int32")
    return out.reset_index()


def model_names(df: pd.DataFrame) -> list[str]:
    return [c[: -len("__outcome")] for c in df.columns if c.endswith("__outcome")]


def summarize(df: pd.DataFrame, project: str, version: str) -> pd.DataFrame:
    """モデルごとの TP・FN・FP・TN の数。"""
    rows = []
    for m in model_names(df):
        n = df[f"{m}__outcome"].value_counts()
        if n.sum():
            rows.append({"project": project, "version": version, "model": m, **{o: int(n.get(o, 0)) for o in OUTCOMES}})
    return pd.DataFrame(rows, columns=["project", "version", "model", *OUTCOMES])


def agreement(df: pd.DataFrame, project: str, version: str) -> pd.DataFrame:
    """2 つのモデルの組ごとに、両方当てた・片方だけ当てた・両方外した数（正例と負例を分ける）。"""
    names = [m for m in model_names(df) if df[f"{m}__outcome"].notna().any()]
    hit = {m: df[f"{m}__outcome"].isin(HIT).to_numpy() for m in names}
    has = {m: df[f"{m}__outcome"].notna().to_numpy() for m in names}
    rows = []
    for a, b in itertools.combinations(names, 2):
        for label in (1, 0):
            w = has[a] & has[b] & (df["y_true"].to_numpy() == label)
            x, y = hit[a][w], hit[b][w]
            rows.append({"project": project, "version": version, "model_a": a, "model_b": b, "y_true": label,
                         "both_hit": int((x & y).sum()), "only_a": int((x & ~y).sum()), "only_b": int((~x & y).sum()),
                         "both_miss": int((~x & ~y).sum())})
    return pd.DataFrame(rows, columns=["project", "version", "model_a", "model_b", "y_true", "both_hit", "only_a", "only_b",
                                       "both_miss"])


def select(df: pd.DataFrame, hit: list[str], miss: list[str], label: int | None, day: str | None) -> pd.DataFrame:
    """当てた（TP・TN）・外した（FN・FP）・正解・日で絞る。条件は全部を満たす行。"""
    known = model_names(df)
    unknown = [m for m in [*hit, *miss] if m not in known]
    if unknown:
        raise SystemExit(f"知らないモデルの名前です：{unknown}\n使える名前：{', '.join(known)}")
    keep = np.ones(len(df), dtype=bool)
    for m in hit:
        keep &= df[f"{m}__outcome"].isin(HIT).to_numpy()
    for m in miss:
        keep &= df[f"{m}__outcome"].isin(("FN", "FP")).to_numpy()
    if label is not None:
        keep &= (df["y_true"] == label).to_numpy()
    if day is not None:
        keep &= (df["day"] == day).to_numpy()
    return df[keep].reset_index(drop=True)


def condition_name(hit: list[str], miss: list[str], label: int | None, day: str | None) -> str:
    parts = [f"hit-{m}" for m in hit] + [f"miss-{m}" for m in miss]
    parts += [f"label{label}"] if label is not None else []
    parts += [day] if day is not None else []
    return "_".join(parts)


def change_url(project: str, repo: str, number: int) -> str:
    """ブラウザで開く Gerrit の URL（API の URL から、ログイン用の /a を除いたもの）。"""
    from src.common.bot_detection import GERRIT_PROJECTS
    return f"{GERRIT_PROJECTS[project]['host'].rstrip('/').removesuffix('/a')}/c/{repo}/+/{number}"


def add_details(df: pd.DataFrame, project: str, features: list[str], eval_tab: dict, changes_dir: Path) -> pd.DataFrame:
    """Change の題名・Gerrit の URL・その日の特徴量の値を付ける。"""
    titles, urls = {}, {}
    for cid in df["change_id"].unique():
        p = changes_dir / f"change_{cid}.json"
        if p.exists():
            c = json.loads(p.read_text(encoding="utf-8"))
            titles[cid], urls[cid] = c.get("subject"), change_url(project, c.get("project"), cid)
        else:
            logger.warning(f"[{project}] Change {cid} の記録がありません（題名と URL は空にします）：{p}")
    names = [str(n) for n in eval_tab["feature_names"]]
    feats = pd.DataFrame(eval_tab["features"][:, [names.index(f) for f in features]], columns=features)
    feats.insert(0, "change_id", eval_tab["change_id"].astype(np.int64))
    feats.insert(0, "day", eval_tab["t"].astype("datetime64[D]").astype(str))
    out = df.copy()
    out.insert(2, "title", out["change_id"].map(titles))
    out.insert(3, "url", out["change_id"].map(urls))
    merged = out.merge(feats[feats["day"].isin(out["day"].unique())], on=KEYS, how="left")
    if len(merged) != len(out):
        raise ValueError(f"[{project}] 評価期間の表に、同じ日の同じ Change が 2 行以上あります")
    return merged


def _replace_rows(path: Path, new: pd.DataFrame, project: str, version: str) -> None:
    """まとめの CSV の、その版の行だけを差し替える（ほかの版の行は残す）。"""
    if path.exists():
        old = pd.read_csv(path, dtype={"version": str})
        old = old[~((old["project"] == project) & (old["version"] == version))]
        new = pd.concat([old, new], ignore_index=True) if len(old) else new
    new.sort_values(["project", "version"], kind="stable").to_csv(path, index=False)


def run_review(project: str, versions: list[str], *, out_root: Path, lw_base: Path, window_labels: list[str],
               hit: list[str], miss: list[str], label: int | None, day: str | None, details) -> list[Path]:
    """版ごとに見返し用の表とまとめを書く。details：絞り込んだ表に題名・URL・特徴量を付ける関数。"""
    root, written = out_root / "review", []
    for version in versions:
        found, lacking = sources(out_root, lw_base, project, version, window_labels)
        if lacking:
            logger.warning(f"[{project} {version}] 結果のないモデル（列は空にします）：{', '.join(lacking)}")
        if not found:
            logger.warning(f"[{project} {version}] 結果が 1 つもないので飛ばします")
            continue
        df = build(found, lacking)
        d = root / project
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{version}.csv.gz"
        df.to_csv(path, index=False, compression="gzip")
        written.append(path)
        _replace_rows(root / "summary.csv", summarize(df, project, version), project, version)
        _replace_rows(root / "agreement.csv", agreement(df, project, version), project, version)
        logger.info(f"[{project} {version}] 書いた：{path}（{len(df):,} 行・モデル {len(found)}）")
        cond = condition_name(hit, miss, label, day)
        if cond:
            sub = details(select(df, hit, miss, label, day))
            out = d / f"{version}_{cond}.csv"
            sub.to_csv(out, index=False)
            written.append(out)
            logger.info(f"[{project} {version}] 絞り込み：{out}（{len(sub):,} 行）")
    return written
