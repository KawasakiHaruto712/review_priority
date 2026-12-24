"""リリースごとに 1 回学習し、その版の全評価日を予測する（design.md §9.2・§9.8）。

続きから回す単位は（版, seed）。済んだ seed は _parts/ に 1 つずつ書き、全部の seed が済んだら
metrics.csv・predictions.csv.gz にまとめる。途中で止まった seed は学習からやり直す。
"""
from __future__ import annotations

import logging
import shutil
import time
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from analysis.preliminary.baseline_comparison import constants as C
from analysis.preliminary.baseline_comparison import rules
from analysis.preliminary.baseline_comparison import run as R
from analysis.preliminary.baseline_comparison.data import ReleaseTrain
from analysis.preliminary.lookback_window import metrics as M
from analysis.preliminary.lookback_window import constants as LW

logger = logging.getLogger(__name__)

METRIC_COLUMNS = R.METRIC_COLUMNS + rules.RULE_COLUMNS


class SettingsChangedError(RuntimeError):
    """途中まで回した結果と、今の設定が違う（混ぜないために止める）。"""


def _part(out_dir: Path, seed: int, kind: str) -> Path:
    return out_dir / C.PARTS_DIR / f"seed{seed}_{kind}"


def _write_atomic(df: pd.DataFrame, path: Path, gzip: bool) -> None:
    """途中で止まっても壊れたファイルを残さないように、別の名前で書いてから名前を替える。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, compression="gzip" if gzip else None)
    tmp.replace(path)


def read_metrics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"day": str, "window": str, "missing_reason": str}, float_precision="round_trip")
    return df


def read_predictions(path: Path, **kw) -> pd.DataFrame:
    """予測を読む。score は書いたときと同じ値に戻す（round_trip）。行の並びは予測したときのまま。"""
    return pd.read_csv(path, compression="gzip", float_precision="round_trip",
                       dtype={"day": str, "window": str, "seed": np.int16, "change_id": np.int64, "y_true": np.float32,
                              "score": np.float64}, **kw)


def _restore_parts(out_dir: Path) -> None:
    """まとめた後に seed を足すとき、済んだ分を seed ごとのファイルに戻す。"""
    mp, pp = out_dir / C.METRICS_FILE, out_dir / C.PREDICTIONS_FILE
    if not mp.exists() or not pp.exists():
        return
    m, p = read_metrics(mp), read_predictions(pp)
    for seed in sorted(m["seed"].unique()):
        if not _part(out_dir, seed, C.METRICS_FILE).exists():
            _write_atomic(p[p["seed"] == seed], _part(out_dir, seed, C.PREDICTIONS_FILE), gzip=True)
            _write_atomic(m[m["seed"] == seed], _part(out_dir, seed, C.METRICS_FILE), gzip=False)


def predict_seed(model, name: str, train: ReleaseTrain, day_sets: dict, eval_dates: list[date], seed: int,
                 fit_sec: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """学習済みの 1 つのモデルで全評価日を予測する。(metrics, predictions) を返す。"""
    rows, preds = [], []
    for X in eval_dates:
        es = day_sets.get(X)
        if es is None or len(es) == 0:
            continue                                   # その日に開いている Change が無い（lookback_window と同じく行を作らない）
        yt = np.asarray(es.labels, dtype=float)
        n_pos, n_neg = int(yt.sum()), int(len(yt) - yt.sum())
        if n_pos < 1 or n_neg < 1:
            reason, mv = "eval_single_class", None
        else:
            score = np.asarray(model.score(es), dtype=float)
            if len(score) != len(yt) or not np.all(np.isfinite(score)):
                raise ValueError(f"{X}：出力の数が合わないか、NaN・無限大があります")
            mv = rules.blank_meaningless(name, M.compute_day_metrics(yt, score, LW.K_LIST, LW.CLASSIFY_THRESHOLD))
            mv.update(rules.scores_of(yt, rules.judge(rules.RULE_OF_MODEL[name], score, model.rule_k)))
            reason = ""
            preds.append(pd.DataFrame({"day": X.isoformat(), "window": C.WINDOW_LABEL, "seed": seed,
                                       "change_id": np.asarray(es.ids, dtype=np.int64), "y_true": yt, "score": score}))
        row = R._row(X.isoformat(), seed, n_pos, n_neg, train.n_pos, train.n_neg, reason, mv, fit_sec, len(train.labels))
        for c in rules.RULE_COLUMNS:
            row[c] = (mv or {}).get(c, M.NAN)
        rows.append(row)
    pdf = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame(columns=R.PRED_COLUMNS)
    return pd.DataFrame(rows, columns=METRIC_COLUMNS), pdf[R.PRED_COLUMNS]


def run_release_version(train: ReleaseTrain, day_sets: dict, eval_dates: list[date], seeds: list[int], out_dir: Path, *,
                        model: str, build: Callable[[], object], n_jobs: int = 1, meta: dict | None = None) -> dict:
    """1 つの版を、seed ごとに 1 回ずつ学習して予測する。返す値は run_meta.json の中身。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    prev = R.read_meta(out_dir) or {}
    meta = dict(meta or {})
    now = {"model_params": C.MODEL_PARAMS[model], "train_end": train.end.isoformat()}
    if prev and any(prev.get(k) != v for k, v in now.items()):
        raise SettingsChangedError(f"{out_dir} の途中までの結果は、今と違う設定か学習の区間で作られています。"
                                   f"作り直すなら --overwrite を付けてください（前：{ {k: prev.get(k) for k in now} }、今：{now}）")
    if set(seeds) - set(prev.get("seeds") or []):
        _restore_parts(out_dir)                        # まとめた後に seed を足す場合
    meta.update(now)
    meta.update({"complete": False, "seeds": sorted(set(seeds) | set(prev.get("seeds") or [])), "n_eval_dates": len(eval_dates),
                 "started_at": prev.get("started_at") or datetime.now(timezone.utc).isoformat(),
                 "code_commit": R._git_commit(), "tool_versions": R._versions(),
                 "rule": rules.RULE_OF_MODEL[model], "rule_k": prev.get("rule_k"),
                 "n_train": len(train.labels), "n_pos_train": train.n_pos, "n_neg_train": train.n_neg,
                 "per_seed": prev.get("per_seed") or {}, "errors": {}})
    R.write_meta(out_dir, meta)

    for seed in meta["seeds"]:
        if _part(out_dir, seed, C.METRICS_FILE).exists():
            continue
        try:
            if train.n_pos < 1 or train.n_neg < 1:
                raise ValueError("学習データが正例だけか負例だけです")
            t0 = time.perf_counter()
            m = build().fit(train, int(seed), n_jobs)
            fit_sec = time.perf_counter() - t0
            mdf, pdf = predict_seed(m, model, train, day_sets, eval_dates, int(seed), fit_sec)
            stem = out_dir / C.MODELS_DIR / f"seed{seed}"
            stem.parent.mkdir(parents=True, exist_ok=True)
            m.save(stem)
            if not any(stem.parent.iterdir()):
                stem.parent.rmdir()                    # 保存しないモデル（木）
            _write_atomic(pdf, _part(out_dir, seed, C.PREDICTIONS_FILE), gzip=True)
            _write_atomic(mdf, _part(out_dir, seed, C.METRICS_FILE), gzip=False)      # これがあれば「済んだ」（最後に書く）
            meta["per_seed"][str(seed)] = {"fit_sec": fit_sec, **m.info()}
            meta["rule_k"] = m.rule_k
            f1 = mdf["f1_rule"].mean()
            logger.info(f"{model} seed {seed}：学習 {len(train.labels):,} 行（正例 {train.n_pos:,}）・{fit_sec:.0f} 秒・"
                        f"評価 {int((mdf['missing'] == 0).sum())} 日・F1 の平均 {f1:.3f}")
        except Exception as e:                          # 止めずに次の seed へ。もう一度回すと取り直す（§4 と同じ扱い）
            meta["errors"][str(seed)] = f"{type(e).__name__}: {e}"[:300]
            logger.exception(f"[{out_dir} seed {seed}] 学習・予測で例外（記録して次の seed へ進みます）")
        R.write_meta(out_dir, meta)
    return finalize(out_dir, meta)


def finalize(out_dir: Path, meta: dict) -> dict:
    """全部の seed が済んでいれば、1 つのファイルにまとめる。予測の行の並びは、予測したときのまま（同じ点数の扱いのため）。"""
    left = [s for s in meta["seeds"] if not _part(out_dir, s, C.METRICS_FILE).exists()]
    if left:
        logger.warning(f"{out_dir}：まだ済んでいない seed {left}（{meta['errors']}）。もう一度回すと取り直します")
        R.write_meta(out_dir, meta)
        return meta
    m = pd.concat([read_metrics(_part(out_dir, s, C.METRICS_FILE)) for s in meta["seeds"]], ignore_index=True)
    p = pd.concat([read_predictions(_part(out_dir, s, C.PREDICTIONS_FILE)) for s in meta["seeds"]], ignore_index=True)
    m = m.sort_values(["day", "seed"], kind="stable").reset_index(drop=True)
    p = p.sort_values(["day", "seed"], kind="stable").reset_index(drop=True)
    _write_atomic(p, out_dir / C.PREDICTIONS_FILE, gzip=True)
    _write_atomic(m, out_dir / C.METRICS_FILE, gzip=False)
    meta.update({"complete": True, "finished_at": datetime.now(timezone.utc).isoformat(), "n_metric_rows": len(m),
                 "n_prediction_rows": len(p), "fit_sec_total": sum(v["fit_sec"] for v in meta["per_seed"].values())})
    R.write_meta(out_dir, meta)
    shutil.rmtree(out_dir / C.PARTS_DIR)
    logger.info(f"書き出した：{out_dir}（評価の行 {len(m)}・予測 {len(p):,} 件・学習の合計 {meta['fit_sec_total'] / 60:.1f} 分）")
    return meta


def rescore(predictions: pd.DataFrame, rule: str, k: int | None = None) -> pd.DataFrame:
    """保存した予測から、線の引き方を変えて（日, seed）ごとの F1 などを出し直す（モデルは回さない。§9.5）。"""
    rows = []
    for (day, seed), g in predictions.groupby(["day", "seed"], sort=True):
        rows.append({"day": day, "seed": int(seed),
                     **rules.scores_of(g["y_true"], rules.judge(rule, g["score"].to_numpy(), k))})
    return pd.DataFrame(rows, columns=["day", "seed", *rules.RULE_COLUMNS])
