"""表を読んで特徴量を選び直し、結果を書く（design.md §3.3・§3.5）。

リポジトリごとに次の順で外す（2026-12-16。§3.5）：
1. 代わりの値が 1 件でも入る特徴量（事前学習の表と評価期間の表の両方の印で数える）。
   コードの情報の平均・最大の 4 個（読めるファイルが 0 個の版で値が決まらず 0 を入れている）も、決まった一覧で 6 件とも外す（2026-12-17）
事前学習の表は最後の締めまであるので、2・3 は最初の版の締め（前日の終わり）までの行だけで見る（2026-12-23。§7.3）。
2. 値が一定の列（事前学習の表で標準偏差が 0）
3. 相関（事前学習の表で |ρ| ≥ 0.7 の組に AutoSpearman の 1 段目）
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import table_constants as C
from src.features.table import load_table
from src.features.autospearman import auto_spearman, spearman_matrix, strong_pairs, other_mean
from src.features.code import constants as CODE
from src.features.code.build import read_shard, shard_path

logger = logging.getLogger(__name__)

REASON_FILLED = "filled"            # 代わりの値が入る（§3.5 の 2）
REASON_UNDEFINED = "undefined"      # 読めるファイルが 0 個の版で値が決まらない（コードの平均・最大の 4 個。§3.5 の 2。2026-12-17）
REASON_CONSTANT = "constant"        # 値が一定（§3.5 の 3）
REASON_CORRELATION = "correlation"  # 相関（§3.5 の 4）
STEP_COLUMNS = ["step", "feature_a", "feature_b", "rho", "other_mean_a", "other_mean_b", "kept", "dropped"]


def _check_names(project: str, period: str, tab: dict) -> None:
    names = [str(n) for n in tab["feature_names"]]
    if names != C.ALL_FEATURE_NAMES:
        raise ValueError(f"[{project}] {period} の表の特徴量（{len(names)} 個）が今の 79 個の並びと違います。"
                         f"表を作り直してください（feature_table/design.md §2.2）")
    if [str(n) for n in tab["filled_names"]] != C.FILLABLE_NAMES:
        raise ValueError(f"[{project}] {period} の表の代わりの値の印の並びが今と違います")


def first_cutoff(project: str, rel_df: pd.DataFrame) -> datetime:
    """最初の評価の版の締め切り（選び直しに使う行の終わり。§7.3。2026-12-23）。"""
    from src.common import settings as pre
    from src.model.build_encoders import _resolve_cutoff
    return _resolve_cutoff(rel_df, project, pre.project_config(project)["versions"][0])[0]


def rows_until(t: np.ndarray, end: datetime, project: str) -> int:
    """t（昇順）が end 以前の行の数。表が end の日まで届いていなければ止める。"""
    if len(t) == 0 or t[-1].astype("datetime64[D]") < np.datetime64(end, "D"):
        raise ValueError(f"[{project}] 事前学習の表が最初の版の締め（{end.date()}）まで届いていません。表を作り直してください（§7.1）")
    return int(np.searchsorted(t, np.datetime64(end, "us"), side="right"))


def _meta(project: str, period: str, table_root: Path) -> dict | None:
    path = Path(table_root) / project / f"{period}_meta.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def select_project(feats: np.ndarray, filled_pre: np.ndarray, filled_eval: np.ndarray,
                   threshold: float = C.SPEARMAN_THRESHOLD) -> dict:
    """1 件のリポジトリの選び直し（§3.5 の 2〜4）。

    feats は事前学習の表の特徴量（行数 × 79。並びは C.ALL_FEATURE_NAMES）、filled_* は両方の表の印（行数 × 20）。
    返す辞書：excluded_filled・excluded_undefined・excluded_constant（名前の列）、candidates（2・3 の後）、rho（候補の相関行列）、kept・steps（4 の結果）、
    filled_counts（特徴量ごとの、両方の表で代わりの値が入った行数の組）。
    """
    names = C.ALL_FEATURE_NAMES
    n_pre, n_eval = filled_pre.sum(axis=0), filled_eval.sum(axis=0)
    filled_counts = {n: (int(n_pre[k]), int(n_eval[k])) for k, n in enumerate(C.FILLABLE_NAMES)}
    excluded_filled = [n for n in names if n in filled_counts and sum(filled_counts[n]) > 0]
    excluded_undefined = [n for n in names if n in set(C.UNDEFINED_WITHOUT_CODE)]
    out = set(excluded_filled) | set(excluded_undefined)
    rest = [k for k, n in enumerate(names) if n not in out]
    excluded_constant = [names[k] for k in rest if len(feats) == 0 or np.all(feats[:, k] == feats[0, k])]
    cand_idx = [k for k in rest if names[k] not in set(excluded_constant)]
    candidates = [names[k] for k in cand_idx]
    rho = spearman_matrix(feats[:, cand_idx])
    kept, steps = auto_spearman(candidates, rho, threshold)
    return {"excluded_filled": excluded_filled, "excluded_undefined": excluded_undefined,
            "excluded_constant": excluded_constant, "candidates": candidates,
            "rho": rho, "kept": kept, "steps": steps, "filled_counts": filled_counts}


def _selected_rows(project: str, res: dict) -> list[dict]:
    """selected.csv の行：79 個ごとに、残るか落ちるかと落ちた理由（§3.3・§3.5 の 7）。"""
    partner = {s["dropped"]: s["kept"] for s in res["steps"]}
    kept = set(res["kept"])
    rows = []
    for n in C.ALL_FEATURE_NAMES:
        if n in res["excluded_filled"]:
            reason = REASON_FILLED
        elif n in res["excluded_undefined"]:
            reason = REASON_UNDEFINED
        elif n in res["excluded_constant"]:
            reason = REASON_CONSTANT
        elif n not in kept:
            reason = REASON_CORRELATION
        else:
            reason = ""
        fp, fe = res["filled_counts"].get(n, (0, 0))
        rows.append({"project": project, "feature": n, "kept": int(n in kept), "reason": reason,
                     "dropped_for": partner.get(n, ""), "filled_rows_pretrain": fp, "filled_rows_eval": fe})
    return rows


def _summary_rows(project: str, feats: np.ndarray, filled_pre: np.ndarray, filled_eval: np.ndarray) -> list[dict]:
    """特徴量ごとの、代わりの値を入れた割合（両方の表）と 0 でない値の割合（feature_summary.csv。§3.3・§3.5 の 7）。"""
    fpos = {n: k for k, n in enumerate(C.FILLABLE_NAMES)}
    n_pre, n_eval = len(feats), len(filled_eval)
    rows = []
    for j, name in enumerate(C.ALL_FEATURE_NAMES):
        col = feats[:, j]
        k = fpos.get(name)
        rows.append({"project": project, "feature": name, "rows": n_pre,
                     "filled_rate": float(filled_pre[:, k].mean()) if k is not None and n_pre else 0.0,
                     "rows_eval": n_eval,
                     "filled_rate_eval": float(filled_eval[:, k].mean()) if k is not None and n_eval else 0.0,
                     "nonzero_rate": float(np.mean(col != 0)) if n_pre else 0.0,
                     "constant": bool(n_pre and np.all(col == col[0]))})
    return rows


def no_code_versions(project: str, code_root: Path = CODE.OUTPUT_ROOT) -> dict | None:
    """コードの特徴量の表で、状態が ok の版の数と、そのうち読めて削除していないファイルが 0 個（lizard_files_now = 0）の版の数。
    平均・最大の 4 個を外す裏づけ（§3.5 の 2。2026-12-17）。表がそろっていなければ None（数えられなかったことを残す）。"""
    out_dir = Path(code_root) / project
    paths = [shard_path(out_dir, s) for s in range(CODE.SHARDS)]
    if not all(p.exists() for p in paths):
        return None
    ok = zero = 0
    for path in paths:
        for r in read_shard(path):
            if r["status"] == CODE.STATUS_OK:
                ok += 1
                zero += int(int(r["lizard_files_now"]) == 0)
    return {"ok_versions": ok, "no_code_versions": zero}


def run(projects: list[str], table_root: Path = C.TABLE_ROOT, out_dir: Path = C.SELECTION_ROOT,
        threshold: float = C.SPEARMAN_THRESHOLD, code_root: Path = CODE.OUTPUT_ROOT,
        rel_df: pd.DataFrame | None = None) -> dict[str, list[str]]:
    """リポジトリごとに選び直して結果を書く（§3.5）。リポジトリごとの残る特徴量（表の並び）を返す。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected, summary, metas, kept_by_project, no_code = [], [], {}, {}, {}
    if rel_df is None:
        from src.common.data_loader import load_release_dates
        rel_df = load_release_dates()
    ends = {p: first_cutoff(p, rel_df) for p in projects}
    for p in projects:
        ev = load_table(p, C.PERIOD_EVAL, root=table_root)       # 評価期間の表は印だけ使う（先に読んで捨てる）
        _check_names(p, C.PERIOD_EVAL, ev)
        filled_eval = ev["filled"]
        del ev
        tab = load_table(p, C.PERIOD_PRETRAIN, root=table_root)
        _check_names(p, C.PERIOD_PRETRAIN, tab)
        n = rows_until(tab["t"], ends[p], p)
        feats, filled_pre = tab["features"][:n], tab["filled"][:n]
        del tab
        logger.info(f"[{p}] 事前学習の表 {feats.shape[0]} 行（最初の版の締め {ends[p].date()} まで）・評価期間の表 {filled_eval.shape[0]} 行")
        res = select_project(feats, filled_pre, filled_eval, threshold)
        cand = res["candidates"]
        pd.DataFrame(res["rho"], index=cand, columns=cand).to_csv(out_dir / f"corr_{p}.csv")
        pairs = [{"feature_a": cand[i], "feature_b": cand[j], "rho": float(res["rho"][i, j]),
                  "other_mean_a": other_mean(res["rho"], i, j), "other_mean_b": other_mean(res["rho"], j, i)}
                 for i, j in strong_pairs(res["rho"], threshold)]
        pd.DataFrame(pairs, columns=["feature_a", "feature_b", "rho", "other_mean_a", "other_mean_b"]).to_csv(
            out_dir / f"pairs_{p}.csv", index=False)
        pd.DataFrame(res["steps"], columns=STEP_COLUMNS).to_csv(out_dir / f"steps_{p}.csv", index=False)
        selected += _selected_rows(p, res)
        summary += _summary_rows(p, feats, filled_pre, filled_eval)
        metas[p] = {period: _meta(p, period, table_root) for period in C.PERIODS}
        kept_by_project[p] = res["kept"]
        no_code[p] = no_code_versions(p, code_root)
        if no_code[p] is None:
            logger.warning(f"[{p}] コードの特徴量の表がそろっていないので、読めるファイルが 0 個の版を数えられません（平均・最大の 4 個は決まりどおり外す）")
        else:
            logger.info(f"[{p}] 読めるファイルが 0 個の版 {no_code[p]['no_code_versions']} / {no_code[p]['ok_versions']}"
                        f"（平均・最大の 4 個を外す裏づけ。§3.5 の 2）")
            if no_code[p]["no_code_versions"] == 0:
                logger.warning(f"[{p}] 読めるファイルが 0 個の版がありません。平均・最大の 4 個を外す理由がこのリポジトリには当たらないので、本人に相談する")
        logger.info(f"[{p}] 代わりの値で {len(res['excluded_filled'])} 個・値が決まらないので {len(res['excluded_undefined'])} 個・値が一定で {len(res['excluded_constant'])} 個・"
                    f"相関で {len(res['steps'])} 個を外し、{len(res['kept'])} 個を残す")
        del feats, filled_pre, filled_eval
    pd.DataFrame(selected).to_csv(out_dir / "selected.csv", index=False)
    pd.DataFrame(summary).to_csv(out_dir / "feature_summary.csv", index=False)
    with open(out_dir / "selection_meta.json", "w", encoding="utf-8") as fh:
        json.dump({"created_at": datetime.now(timezone.utc).isoformat(), "projects": projects, "threshold": threshold,
                   "kept_counts": {p: len(k) for p, k in kept_by_project.items()}, "no_code_versions": no_code,
                   "rows_until": {p: e.isoformat() for p, e in ends.items()},      # 相関を取った行の終わり（§7.3）
                   "table_meta": metas},
                  fh, ensure_ascii=False, indent=2)
    return kept_by_project
