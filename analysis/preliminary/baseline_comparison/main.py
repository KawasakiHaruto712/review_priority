"""従来研究のモデルを、④（lookback_window）と同じ評価日・行・指標で回す入口（design.md §4）。

実行例：
    python3 -m src.analysis.preliminary_analysis.baseline_comparison.main --model brf --features selected --retrain daily
    python3 -m src.analysis.preliminary_analysis.baseline_comparison.main --project go --max-days 3        # 動きの確かめ（_trial に出す）
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time

from src.analysis.background_problem.common.data_loader import load_release_dates
from src.analysis.preliminary_analysis.baseline_comparison import constants as C
from src.analysis.preliminary_analysis.baseline_comparison import data, run
from src.analysis.preliminary_analysis.feature_table import constants as FT
from src.analysis.preliminary_analysis.lookback_window.sweep import window_sweep
from src.analysis.preliminary_analysis.lookback_window.utils import constants as LW
from src.analysis.preliminary_analysis.pretrained_encoders.features.feature_set import model_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)


def default_n_jobs() -> int:
    """木を作るのに使うコアの数の既定：環境変数 OMP_NUM_THREADS、無ければ CPU の数（design.md §3.2）。"""
    v = os.environ.get("OMP_NUM_THREADS")
    return int(v) if v and v.isdigit() and int(v) > 0 else (os.cpu_count() or 1)


def out_dir_for(model: str, features: str, retrain: str, project: str, version: str, trial: bool):
    root = C.OUTPUT_ROOT / C.TRIAL_DIR if trial else C.OUTPUT_ROOT
    return root / model / features / retrain / project / version


def run_project(project: str, *, model: str, features_name: str, retrain: str, seeds: list[int], n_jobs: int,
                max_days: int | None, overwrite: bool) -> None:
    t0 = time.perf_counter()
    rel_df = load_release_dates()
    features = model_features(project)                     # そのリポジトリの選び直し後の一覧（design.md §2）
    pre_tab, pre_meta = data.load_checked(project, FT.PERIOD_PRETRAIN, rel_df)
    eval_tab, eval_meta = data.load_checked(project, FT.PERIOD_EVAL, rel_df)
    train = data.combine_train(pre_tab, eval_tab, features)
    del pre_tab
    logger.info(f"[{project}] 学習に使える全期間：{len(train.days):,} 行（{train.days.min()}〜{train.days.max()}）・"
                f"特徴量 {len(features)} 個・seed {seeds}・コア {n_jobs}（表の読み込み {time.perf_counter() - t0:.0f} 秒）")

    trial = max_days is not None
    for version in LW.versions_for(project):
        try:
            cs_R, ce_R = window_sweep.release_cycle(rel_df, project, version)
        except ValueError as e:
            logger.warning(f"スキップ [{project} {version}]: {e}")
            continue
        out = out_dir_for(model, features_name, retrain, project, version, trial)
        prev = run.read_meta(out)
        if prev and prev.get("complete") and not overwrite:
            logger.info(f"[{project} {version}] 済み（{out}）。作り直すなら --overwrite")
            continue
        if overwrite and out.exists():
            shutil.rmtree(out)
        # 評価日に予測する Change は lookback_window と同じ関数・同じ範囲で切り出す（design.md §1）
        span_start = window_sweep.span_start_for(cs_R)
        day_sets = window_sweep.build_day_sets(eval_tab, span_start, ce_R, features)
        eval_dates = [d for d in sorted(day_sets) if cs_R.date() <= d <= ce_R.date()]
        if trial:
            eval_dates = eval_dates[:max_days]
        logger.info(f"--- [{project} {version}] サイクル {cs_R.date()}〜{ce_R.date()}・評価日 {len(eval_dates)} 日 → {out}")
        meta = {"project": project, "version": version, "model": model, "features_name": features_name,
                "retrain": retrain, "features": features, "cycle": [cs_R.isoformat(), ce_R.isoformat()],
                "n_jobs": n_jobs, "trial_max_days": max_days,
                "tables": {"pretrain": (pre_meta.get("fingerprint") or {}).get("sha256"),
                           "eval": (eval_meta.get("fingerprint") or {}).get("sha256")}}
        run.run_version(train, day_sets, eval_dates, seeds, out, model=model, n_jobs=n_jobs, meta=meta)
    logger.info(f"[{project}] 終わり（{(time.perf_counter() - t0) / 3600:.2f} 時間）")


def main() -> None:
    ap = argparse.ArgumentParser(description="従来研究のモデルとの比べ（design.md）")
    ap.add_argument("--mode", choices=["run", "report"], default="run",
                    help="run：学習・予測（既定）。report：② と ④ を並べた表と図（保存済みの結果を読むだけ。design.md §8）")
    ap.add_argument("--metric", nargs="+", default=None, help="report の指標（既定 f1_plugin auc map recall@pos）")
    ap.add_argument("--smooth", type=int, default=7, help="report の図の移動平均の日数（1 で日ごとのまま）")
    ap.add_argument("--model", choices=C.MODELS, default="brf")
    ap.add_argument("--features", choices=C.FEATURE_SETS, default="selected")
    ap.add_argument("--retrain", choices=C.RETRAINS, default="daily")
    ap.add_argument("--project", default=None, help="1 件だけ回す（省くと lookback_window の PROJECTS を順に）")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(C.DEFAULT_SEEDS))
    ap.add_argument("--n-jobs", type=int, default=None, help="木を作るのに使うコアの数（既定：OMP_NUM_THREADS か CPU の数）")
    ap.add_argument("--max-days", type=int, default=None, help="各版の最初の N 日だけ回す（動きの確かめ。出力は _trial の下）")
    ap.add_argument("--overwrite", action="store_true", help="済んだ版も作り直す（その版の出力を消してから回す）")
    args = ap.parse_args()

    projects = list(LW.PROJECTS) if args.project in (None, "all") else [args.project]
    if args.mode == "report":
        from src.analysis.preliminary_analysis.baseline_comparison import report
        from src.analysis.preliminary_analysis.pretrained_encoders.utils import variant
        lw_root = variant.subdir(getattr(LW, "BASE_OUTPUT_ROOT", LW.OUTPUT_ROOT), "posw")     # ④ は重みあり版（design.md §8.2）
        brf_root = C.OUTPUT_ROOT / args.model / args.features / args.retrain
        report.run_report(projects, args.metric or report.DEFAULT_METRICS, brf_root=brf_root, lw_root=lw_root,
                          out_root=C.OUTPUT_ROOT / "report", versions_for=LW.versions_for, window_labels=LW.WINDOW_LABELS,
                          lower_is_better=LW.LOWER_IS_BETTER, smooth=args.smooth)
        return
    n_jobs = args.n_jobs or default_n_jobs()
    failed = []
    for project in projects:
        try:
            run_project(project, model=args.model, features_name=args.features, retrain=args.retrain, seeds=args.seeds,
                        n_jobs=n_jobs, max_days=args.max_days, overwrite=args.overwrite)
        except Exception:                                  # 1 件が止まっても次のリポジトリへ進む（最後に失敗を並べる）
            logger.exception(f"[{project}] 止まりました。次のリポジトリへ進みます")
            failed.append(project)
    if failed:
        logger.error(f"止まったリポジトリ：{failed}（もう一度回すと、済んだ日を飛ばして続きから回ります）")
        sys.exit(1)


if __name__ == "__main__":
    main()
