"""評価日ごとに全期間で作り直して予測し、指標を出して保存する（design.md §3〜§5。daily）。

リリースごとに作るほう（release。§9.2）は release.py。

1 日ごとに partial のファイルへ追記し、もう一度回すと済んだ (日, seed) を飛ばす。1 日の例外は error として残して次の日へ進み、
もう一度回したときに取り直す。版の全評価日が済んだら metrics.csv・predictions.csv.gz に書き出す。
"""
from __future__ import annotations

import json
import logging
import subprocess
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from analysis.preliminary.baseline_comparison import constants as C
from analysis.preliminary.baseline_comparison.data import TrainData
from analysis.preliminary.lookback_window import metrics as M
from analysis.preliminary.lookback_window import constants as LW

logger = logging.getLogger(__name__)

PRED_COLUMNS = ["day", "window", "seed", "change_id", "y_true", "score"]
METRIC_COLUMNS = (["day", "window", "seed", "n_pos_eval", "n_neg_eval", "n_pos_train", "n_neg_train",
                   "missing", "missing_reason"] + M.metric_columns(LW.K_LIST) + ["fit_sec", "n_train"])


def make_brf(seed: int, n_jobs: int):
    """Balanced RF（imbalanced-learn 0.14 の既定の設定。random_state と n_jobs だけ決める。design.md §3.2）。

    既定は 0.13 で変わった（0.12 以前は sampling_strategy="auto"・replacement=False・bootstrap=True）。
    版によって違うモデルにならないよう、0.14 の既定の 3 つを明示して渡す。
    """
    from imblearn.ensemble import BalancedRandomForestClassifier
    return BalancedRandomForestClassifier(**C.MODEL_PARAMS["brf"], random_state=seed, n_jobs=n_jobs)


MODEL_FACTORIES: dict[str, Callable[[int, int], object]] = {"brf": make_brf}


def _row(day: str, seed: int, n_pos_e: int, n_neg_e: int, n_pos_t: int, n_neg_t: int,
         reason: str, mvals: dict | None, fit_sec: float, n_train: int) -> dict:
    row = {"day": day, "window": C.WINDOW_LABEL, "seed": seed, "n_pos_eval": n_pos_e, "n_neg_eval": n_neg_e,
           "n_pos_train": n_pos_t, "n_neg_train": n_neg_t, "missing": int(bool(reason)), "missing_reason": reason}
    for col in M.metric_columns(LW.K_LIST):
        row[col] = (mvals or {}).get(col, M.NAN)
    row["fit_sec"] = fit_sec
    row["n_train"] = n_train
    return row


def _append(path: Path, df: pd.DataFrame, gzip: bool) -> None:
    """partial のファイルに追記する（gzip は追記した塊が続いても 1 つのファイルとして読める）。"""
    if df.empty:
        return
    header = not path.exists()
    if gzip:
        df.to_csv(path, mode="ab", index=False, header=header, compression="gzip")
    else:
        df.to_csv(path, mode="a", index=False, header=header)


def _read_partial_metrics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"day": str, "missing_reason": str})
    df["missing_reason"] = df["missing_reason"].fillna("").astype(str)
    return df


def _done_keys(out_dir: Path) -> set[tuple[str, int]]:
    """済んだ (日, seed)。error の日は済んだに入れない（取り直す。design.md §4）。"""
    p = out_dir / C.METRICS_PARTIAL
    if not p.exists():
        return set()
    df = _read_partial_metrics(p)
    ok = ~df["missing_reason"].str.startswith(C.ERROR_PREFIX)
    return {(str(d), int(s)) for d, s in zip(df.loc[ok, "day"], df.loc[ok, "seed"])}


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def _versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for name in ("numpy", "scikit-learn", "imbalanced-learn", "xgboost", "lightgbm", "torch", "torch-geometric"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:                   # 使わないモデルの道具が入っていなくても止めない
            out[name] = None
    return out


def write_meta(out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / C.RUN_META_FILE).write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def read_meta(out_dir: Path) -> dict | None:
    p = out_dir / C.RUN_META_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_version(train: TrainData, day_sets: dict, eval_dates: list[date], seeds: list[int], out_dir: Path, *,
                model: str = "brf", n_jobs: int = 1, meta: dict | None = None,
                factory: Callable[[int, int], object] | None = None) -> dict:
    """1 つの版の評価日すべてを回す。返す値は run_meta.json の中身。

    day_sets：{日 -> TSet}（評価日に予測する Change。lookback_window と同じ切り出し）。
    """
    factory = factory or MODEL_FACTORIES[model]
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(meta or {})
    prev = read_meta(out_dir) or {}
    meta.setdefault("started_at", prev.get("started_at") or datetime.now(timezone.utc).isoformat())
    meta.update({"complete": False, "seeds": list(seeds), "n_eval_dates": len(eval_dates),
                 "code_commit": _git_commit(), "tool_versions": _versions()})
    try:
        meta["model_params"] = factory(seeds[0], n_jobs).get_params()
    except Exception:
        meta["model_params"] = None
    write_meta(out_dir, meta)

    done = _done_keys(out_dir)
    n_err = 0
    for X in eval_dates:
        day_iso = X.isoformat()
        todo = [s for s in seeds if (day_iso, int(s)) not in done]
        if not todo:
            continue
        es = day_sets.get(X)
        if es is None or len(es) == 0:
            continue                                   # その日に開いている Change が無い（lookback_window と同じく行を作らない）
        yt = np.asarray(es.labels, dtype=float)
        n_pos_e, n_neg_e = int(yt.sum()), int(len(yt) - yt.sum())
        n = train.prefix_len(X)                        # X − 1 までの行（design.md §3.1）
        y_tr = train.labels[:n]
        n_pos_t = int(y_tr.sum())
        n_neg_t = int(n - n_pos_t)
        for seed in todo:
            preds: list[tuple] = []
            fit_sec = M.NAN
            try:
                if n_pos_e < 1 or n_neg_e < 1:
                    reason, mv = "eval_single_class", None
                elif n_pos_t < 1 or n_neg_t < 1:
                    reason, mv = "train_single_class", None
                else:
                    clf = factory(int(seed), n_jobs)
                    t0 = time.perf_counter()
                    clf.fit(train.feats[:n], y_tr)
                    fit_sec = time.perf_counter() - t0
                    xe = np.asarray(es.feats, dtype=np.float32)
                    pos = list(clf.classes_).index(1)
                    score = clf.predict_proba(xe)[:, pos]
                    mv = M.compute_day_metrics(yt, score, LW.K_LIST, LW.CLASSIFY_THRESHOLD)
                    reason = ""
                    preds = [(day_iso, C.WINDOW_LABEL, int(seed), int(cid), float(y), float(p))
                             for cid, y, p in zip(es.ids, yt, score)]
            except Exception as e:                     # 止めずに次の日へ。もう一度回すと取り直す（design.md §4）
                n_err += 1
                reason, mv, preds = f"{C.ERROR_PREFIX}{type(e).__name__}: {e}"[:300], None, []
                logger.exception(f"[{day_iso} seed {seed}] 学習・予測で例外（記録して次の日へ進みます）")
            row = _row(day_iso, int(seed), n_pos_e, n_neg_e, n_pos_t, n_neg_t, reason, mv, fit_sec, n)
            _append(out_dir / C.PREDICTIONS_PARTIAL, pd.DataFrame(preds, columns=PRED_COLUMNS), gzip=True)
            _append(out_dir / C.METRICS_PARTIAL, pd.DataFrame([row], columns=METRIC_COLUMNS), gzip=False)
            f1 = row.get("f1_plugin", M.NAN)
            logger.info(f"{day_iso} seed {seed}：学習 {n:,} 行（正例 {n_pos_t:,}）・予測 {len(yt)} 件・"
                        f"{fit_sec:.1f} 秒・F1(plug-in) {f1:.3f}" + (f"・{reason}" if reason else ""))
    return finalize(out_dir, eval_dates, seeds, meta)


def finalize(out_dir: Path, eval_dates: list[date], seeds: list[int], meta: dict) -> dict:
    """全評価日が error なしで済んでいれば、partial を metrics.csv・predictions.csv.gz に書き出す（design.md §5）。"""
    mp = out_dir / C.METRICS_PARTIAL
    if not mp.exists():
        meta["complete"] = False
        write_meta(out_dir, meta)
        return meta
    m = _read_partial_metrics(mp)
    m = m.drop_duplicates(subset=["day", "window", "seed"], keep="last")
    errors = m[m["missing_reason"].str.startswith(C.ERROR_PREFIX)]
    meta["error_days"] = sorted(errors["day"].astype(str).unique().tolist())
    if len(errors):
        logger.warning(f"{out_dir}：例外で予測できなかった日が {len(meta['error_days'])} 日あります"
                       f"（{meta['error_days'][:5]}…）。もう一度回すと取り直します。まだ書き出しません")
        meta["complete"] = False
        write_meta(out_dir, meta)
        return meta
    m = m.sort_values(["day", "seed"]).reset_index(drop=True)
    m["missing_reason"] = m["missing_reason"].where(m["missing_reason"] != "", None)   # 空は lookback_window と同じく空欄で書く
    m.to_csv(out_dir / C.METRICS_FILE, index=False)
    pp = out_dir / C.PREDICTIONS_PARTIAL
    if pp.exists():
        p = pd.read_csv(pp, compression="gzip", dtype={"day": str})
        p = p.drop_duplicates(subset=["day", "window", "seed", "change_id"], keep="last")
        p = p.sort_values(["day", "seed", "change_id"]).reset_index(drop=True)
    else:
        p = pd.DataFrame(columns=PRED_COLUMNS)
    p.to_csv(out_dir / C.PREDICTIONS_FILE, index=False, compression="gzip")
    mp.unlink()
    if pp.exists():
        pp.unlink()
    meta["complete"] = True
    meta["finished_at"] = datetime.now(timezone.utc).isoformat()
    meta["n_metric_rows"] = int(len(m))
    meta["n_prediction_rows"] = int(len(p))
    meta["fit_sec_total"] = float(pd.to_numeric(m["fit_sec"], errors="coerce").sum())
    write_meta(out_dir, meta)
    logger.info(f"書き出した：{out_dir}（評価の行 {len(m)}・予測 {len(p):,} 件・学習の合計 {meta['fit_sec_total'] / 3600:.1f} 時間）")
    return meta
