"""従来研究のモデルを、④（lookback_window）と同じ評価日・行・指標で回す入口（design.md §4）。

実行例：
    python3 -m analysis.preliminary.baseline_comparison.main                                   # constants.RUNS を上から順に
    python3 -m analysis.preliminary.baseline_comparison.main --model rf --features old14       # 表のうち合う行だけ
    python3 -m analysis.preliminary.baseline_comparison.main --project go --max-days 3        # 動きの確かめ（_trial に出す）
    python3 -m analysis.preliminary.baseline_comparison.main --mode report                     # 段階 1・段階 2 の表と §8 の表
    python3 -m analysis.preliminary.baseline_comparison.main --mode review --project go --miss brf_selected \\
        --hit transformer_selected_1w_plugin --label 1                                         # 見返し用の表（§9.13）
"""
from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import time
from datetime import date

from src.common.data_loader import load_release_dates
from analysis.preliminary.baseline_comparison import constants as C
from analysis.preliminary.baseline_comparison import data, release, run
from analysis.preliminary.baseline_comparison.models import builder_for
from analysis.preliminary.baseline_comparison.relations import load_relations
from src.features import table_constants as FT
from src.model.build_encoders import _resolve_cutoff
from analysis.preliminary.lookback_window import window_sweep
from analysis.preliminary.lookback_window import constants as LW
from src.features.feature_set import model_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", stream=sys.stdout)
logger = logging.getLogger(__name__)


def default_n_jobs() -> int:
    """木を作るのに使うコアの数の既定：環境変数 OMP_NUM_THREADS、無ければ CPU の数（design.md §3.2）。"""
    v = os.environ.get("OMP_NUM_THREADS")
    return int(v) if v and v.isdigit() and int(v) > 0 else (os.cpu_count() or 1)


def out_dir_for(model: str, features: str, retrain: str, project: str, version: str, trial: bool):
    root = C.OUTPUT_ROOT / C.TRIAL_DIR if trial else C.OUTPUT_ROOT
    return root / model / features / retrain / project / version


def select_runs(model: str | None = None, features: str | None = None, retrain: str | None = None,
                runs: list[tuple] | None = None) -> list[tuple[str, str, str, int]]:
    """回す行（モデル, 特徴量, 作り直し, 繰り返し）を、表の順に返す（design.md §9.7）。

    何も指定しなければ「回すか」が True の行。1 つでも指定すれば、表のうち合う行を「回すか」に関係なく返す。
    """
    runs = C.RUNS if runs is None else runs
    want = (model, features, retrain)
    if not any(want):
        return [r[:4] for r in runs if r[4]]
    out = [r[:4] for r in runs if all(w is None or w == v for w, v in zip(want, r[:3]))]
    if not out:
        raise SystemExit(f"constants.RUNS に合う行がありません：--model {model} --features {features} --retrain {retrain}")
    return out


def run_project(project: str, *, model: str, features_name: str, retrain: str, seeds: list[int], n_jobs: int,
                max_days: int | None, overwrite: bool) -> bool:
    """1 リポジトリの全部の版を回す。全部の版が済めば True。"""
    t0 = time.perf_counter()
    rel_df = load_release_dates()
    features = model_features(project, features_name)      # 従来の 14 個か、そのリポジトリの選び直し後の一覧（design.md §2・§9.3）
    trial = max_days is not None
    if not overwrite and all(_covers(run.read_meta(out_dir_for(model, features_name, retrain, project, v, trial)), seeds)
                             for v in LW.versions_for(project)):
        logger.info(f"[{project}] {model}/{features_name}/{retrain}：全部の版が済み。作り直すなら --overwrite")
        return True
    pre_tab, pre_meta = data.load_checked(project, FT.PERIOD_PRETRAIN, rel_df)
    eval_tab, eval_meta = data.load_checked(project, FT.PERIOD_EVAL, rel_df)
    relations = None
    if retrain == "daily":
        train = data.combine_train(pre_tab, eval_tab, features)
        del pre_tab
        logger.info(f"[{project}] 学習に使える全期間：{len(train.days):,} 行（{train.days.min()}〜{train.days.max()}）・"
                    f"特徴量 {len(features)} 個・seed {seeds}・コア {n_jobs}（表の読み込み {time.perf_counter() - t0:.0f} 秒）")
    else:
        logger.info(f"[{project}] {model}/{features_name}/{retrain}：特徴量 {len(features)} 個・seed {seeds}・コア {n_jobs}"
                    f"（表の読み込み {time.perf_counter() - t0:.0f} 秒）")
        if model == "gpp":
            relations = load_relations(project)            # 線に使う作者・ファイル・レビュアー（§9.4。Change の JSON から）
    complete = True
    for version in LW.versions_for(project):
        try:
            cs_R, ce_R = window_sweep.release_cycle(rel_df, project, version)
        except ValueError as e:
            logger.warning(f"スキップ [{project} {version}]: {e}")
            complete = False                               # 飛ばした版があれば「済み」とせず、最後の失敗の一覧に載せる
            continue
        out = out_dir_for(model, features_name, retrain, project, version, trial)
        if _covers(run.read_meta(out), seeds) and not overwrite:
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
        if retrain == "daily":
            res = run.run_version(train, day_sets, eval_dates, seeds, out, model=model, n_jobs=n_jobs, meta=meta)
        else:
            cutoff, label = _resolve_cutoff(rel_df, project, version)      # Transformer の事前学習と同じ締め切り（§9.2）
            train = data.release_train(pre_tab, cutoff, features)
            meta["train_cutoff_version"] = label
            res = release.run_release_version(train, day_sets, eval_dates, seeds, out, model=model, n_jobs=n_jobs, meta=meta,
                                              build=builder_for(model, train=train, project=project, features=features,
                                                                relations=relations))
        complete = complete and bool(res["complete"])
    logger.info(f"[{project}] 終わり（{(time.perf_counter() - t0) / 3600:.2f} 時間）")
    return complete


def _covers(meta: dict | None, seeds: list[int]) -> bool:
    """その版が済んでいて、求めた seed を全部含むか。"""
    return bool(meta and meta.get("complete") and set(seeds) <= set(meta.get("seeds") or []))


def run_all(rows: list[tuple[str, str, str, int]], projects: list[str], *, seeds: list[int] | None, n_jobs: int,
            max_days: int | None, overwrite: bool) -> list[str]:
    """表の行を上から順に、リポジトリの順に回す。止まったもの・済まなかったものの一覧を返す。"""
    failed = []
    for model, features_name, retrain, repeats in rows:
        logger.info(f"===== {model}・{features_name}・{retrain} =====")
        for project in projects:
            try:
                ok = run_project(project, model=model, features_name=features_name, retrain=retrain,
                                 seeds=list(range(repeats)) if seeds is None else seeds, n_jobs=n_jobs, max_days=max_days,
                                 overwrite=overwrite)
            except Exception:                              # 1 件が止まっても次へ進む（最後に失敗を並べる）
                logger.exception(f"[{project}] 止まりました。次へ進みます")
                ok = False
            if not ok:
                failed.append(f"{model}/{features_name}/{retrain}/{project}")
    return failed


def review_projects(projects: list[str], args, lw_base) -> None:
    """見返し用の表を作る（design.md §9.13）。"""
    from pathlib import Path

    from analysis.preliminary.baseline_comparison import review
    from src.common.data_loader import DEFAULT_CHANGES_DIR_TEMPLATE

    for project in projects:
        versions = LW.versions_for(project)
        if args.version:
            unknown = [v for v in args.version if v not in versions]
            if unknown:
                raise SystemExit(f"[{project}] 評価する版ではありません：{unknown}（{versions}）")
            versions = args.version
        tab: dict = {}

        def details(df, project=project, tab=tab):
            if not tab:                                    # 特徴量の表は、絞り込んだときだけ 1 回読む
                tab.update(data.load_checked(project, FT.PERIOD_EVAL, load_release_dates())[0])
            return review.add_details(df, project, model_features(project), tab,
                                      Path(str(DEFAULT_CHANGES_DIR_TEMPLATE).format(project=project)))
        review.run_review(project, versions, out_root=C.OUTPUT_ROOT, lw_base=lw_base,
                          window_labels=list(LW.WINDOW_LABELS.values()), hit=args.hit, miss=args.miss, label=args.label,
                          day=args.day, details=details)


def main() -> None:
    ap = argparse.ArgumentParser(description="従来研究のモデルとの比べ（design.md）")
    ap.add_argument("--mode", choices=["run", "report", "review"], default="run",
                    help="run：学習・予測（既定。constants.RUNS の順）。report：段階 1・段階 2 の表と、② と ④ を並べた表と図（§8・§9.9）。"
                         "review：どの Change が当たり、どれが外れたかの表（§9.13）。report と review は保存済みの結果を読むだけ")
    ap.add_argument("--version", nargs="+", default=None, help="review：評価する版（--project と一緒に使う）")
    ap.add_argument("--day", default=None, help="review：この日（YYYY-MM-DD）だけの表を、題名・URL・特徴量つきで別に出す")
    ap.add_argument("--hit", nargs="+", default=[], metavar="モデル", help="review：このモデルが当てた（TP・TN）行だけにする。例 brf_selected")
    ap.add_argument("--miss", nargs="+", default=[], metavar="モデル",
                    help="review：このモデルが外した（FN・FP）行だけにする。例 transformer_selected_1w_plugin")
    ap.add_argument("--label", type=int, choices=[0, 1], default=None, help="review：1 なら実際にレビューされた Change だけにする")
    ap.add_argument("--metric", nargs="+", default=None, help="report の指標（既定 f1_plugin auc map recall@pos）")
    ap.add_argument("--smooth", type=int, default=7, help="report の図の移動平均の日数（1 で日ごとのまま）")
    ap.add_argument("--model", choices=C.MODELS, default=None, help="constants.RUNS のうち、このモデルの行だけを回す")
    ap.add_argument("--features", choices=C.FEATURE_SETS, default=None, help="同じく、この特徴量の行だけを回す")
    ap.add_argument("--retrain", choices=C.RETRAINS, default=None, help="同じく、この作り直し方の行だけを回す")
    ap.add_argument("--project", default=None, help="1 件だけ回す（省くと lookback_window の PROJECTS を順に）")
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="繰り返しの番号（既定は constants.RUNS の回数：0 から順に）")
    ap.add_argument("--n-jobs", type=int, default=None, help="木を作るのに使うコアの数（既定：OMP_NUM_THREADS か CPU の数）")
    ap.add_argument("--max-days", type=int, default=None, help="各版の最初の N 日だけ回す（動きの確かめ。出力は _trial の下）")
    ap.add_argument("--overwrite", action="store_true", help="済んだ版も作り直す（その版の出力を消してから回す）")
    args = ap.parse_args()

    projects = list(LW.PROJECTS) if args.project in (None, "all") else [args.project]
    if args.version and (args.mode != "review" or len(projects) > 1):
        raise SystemExit("--version は、--mode review で --project を 1 件に絞ったときだけ使えます")
    if args.day:
        date.fromisoformat(args.day)                       # 形が違えば、ここで止める
    lw_base = getattr(LW, "BASE_OUTPUT_ROOT", LW.OUTPUT_ROOT)
    if args.mode == "review":
        review_projects(projects, args, lw_base)
        return
    if args.mode == "report":
        from analysis.preliminary.baseline_comparison import report
        from src.model import variant
        lw_root = variant.subdir(lw_base, "posw")          # ④ は重みあり版（design.md §8.2）
        brf_root = C.OUTPUT_ROOT / "brf" / "selected" / "daily"      # ② は毎日作り直した Balanced RF（§8）
        from analysis.preliminary.baseline_comparison import stages
        stages.run_stages(projects, out_root=C.OUTPUT_ROOT, lw_base=lw_base, versions_for=LW.versions_for,
                          window_labels=list(LW.WINDOW_LABELS.values()))      # 段階 1・段階 2（§9.9）
        report.run_report(projects, args.metric or report.DEFAULT_METRICS, brf_root=brf_root, lw_root=lw_root,
                          out_root=C.OUTPUT_ROOT / "report", versions_for=LW.versions_for, window_labels=LW.WINDOW_LABELS,
                          lower_is_better=LW.LOWER_IS_BETTER, smooth=args.smooth)
        return
    rows = select_runs(args.model, args.features, args.retrain)
    failed = run_all(rows, projects, seeds=args.seeds, n_jobs=args.n_jobs or default_n_jobs(), max_days=args.max_days,
                     overwrite=args.overwrite)
    if failed:
        logger.error(f"済まなかったもの：{failed}（もう一度回すと、済んだ分を飛ばして続きから回ります）")
        sys.exit(1)


if __name__ == "__main__":
    main()
