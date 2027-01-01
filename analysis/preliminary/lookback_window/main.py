"""lookback_window オーケストレーション（design.md §10）。

モード:
  --mode run（既定）  : 保存済みエンコーダを load → 日次×窓長 probe → 生予測・指標を保存 → 作図（表＋折れ線）
  --mode plot         : 保存済み metrics.csv から描画のみ（モデルを回さない）
  --mode recompute    : 生予測 predictions.csv.gz から指標テーブルを作り直す（モデル再実行なし）

確認用の窓長（3M・135d・6M と、1 つ前のリリース期間に対する割合）は --mode run --window-set extra（出力先は posw/extra/。design.md §20）。

描画指標は --metric で選択（既定 auc）。--windows で描く窓長を選択。--no-general で基準線を外す。

実行（2026-10-22：run・recompute は --variant 必須。posw ＝ 重みあり版の出力は lookback_window/posw/ の下。design.md §17）:
    python -m analysis.preliminary.lookback_window.main --mode run --variant posw --gpu-share 1.0
    python -m analysis.preliminary.lookback_window.main --mode rank --metric f1_plugin          # 省略時は重みあり版
    python -m analysis.preliminary.lookback_window.main --mode plot --metric recall@10 --variant base
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

import numpy as np
import pandas as pd

from src.common.data_loader import load_release_dates
from analysis.preliminary.lookback_window import metrics as M
from analysis.preliminary.lookback_window import ranking
from analysis.preliminary.lookback_window import rank_io, result_io
from analysis.preliminary.lookback_window import window_sweep
from analysis.preliminary.lookback_window import constants, extra_windows, parallel
from analysis.preliminary.lookback_window import plotter, table
from src.model import build_encoders
from src.model import store
from src.model import set_transformer as st
from src.common import settings as pre_constants
from src.features.feature_set import SELECTED_NAME
from src.model import variant

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                    stream=sys.stdout)
logger = logging.getLogger(__name__)


def _resolve_seeds(project: str, version: str, n_seeds: int | None) -> list[int]:
    """その版のエンコーダの seed を返す。保存済みが要求数に満たなければ、不足分だけ build する
    （lookback_window さえ実行すれば必要数まで揃えて probe 結果まで出せるように。2026-12-22：版ごと。design.md §19）。"""
    cutoff = constants.cutoff_for(project, version)
    build_encoders.check_saved_ends(project, version)      # 締めが今の決まりと違う古いエンコーダなら止める（2026-12-23）
    saved = store.list_seeds(project, cutoff)
    target = n_seeds if n_seeds else pre_constants.N_REPEATS
    missing = [k for k in range(target) if k not in saved]
    # 2026-10-22：重みあり版でも足りなければその場で作る（本人判断。今の版の種類のまま build_and_save が作る。
    # 並べて回している最中は GPU のメモリの前提が小さいので、足りなければ CUDA のメモリ不足で止まる。design.md §17）
    if missing:
        logger.info(f"事前学習モデルが不足（保存 {len(saved)} / 要求 {target}、{project} cutoff={cutoff}）。"
                    f"不足分 seed{missing} を作成します…")
        build_encoders.build_and_save(project=project, version=version, seed_indices=missing)
        saved = store.list_seeds(project, cutoff)
        if not saved:
            raise RuntimeError("事前学習モデルの作成に失敗しました。")
    return saved if n_seeds is None else saved[:n_seeds]


def _is_selected() -> bool:
    """選び直した一覧のエンコーダを使っているか（False なら従来の 14 個。2026-12-24）。"""
    return pre_constants.ENCODER_FEATURE_SET == SELECTED_NAME


def run(project: str, versions: list[str], n_seeds: int | None, window_set: str = "main") -> None:
    """モデルを走らせて生予測・指標を保存する。window_set="extra" なら確認用の窓長（design.md §20）。"""
    rel_df = load_release_dates()
    # 特徴量は feature_table の評価期間の表から読む（2026-10-18 改めた。design.md §3。なければ作り、指紋が違えば止める）
    from src.features.table import ensure_table
    feat_table = ensure_table(project, "eval", rel_df=rel_df)
    device = st.resolve_device()
    logger.info(f"device = {device}")

    for version in versions:
        try:
            cs_R, ce_R = window_sweep.release_cycle(rel_df, project, version)
            prev_days = extra_windows.prev_cycle_days(rel_df, project, version) if window_set == "extra" else None
        except ValueError as e:
            logger.warning(f"スキップ [{project} {version}]: {e}")
            continue
        # その版のエンコーダを load：seed ごとに (encoder, general_head, scaler)（2026-12-22：版ごと。design.md §19）
        cutoff = constants.cutoff_for(project, version)
        seeds = _resolve_seeds(project, version, n_seeds)
        logger.info(f"[{project} {version}] エンコーダ：cutoff={cutoff}、seed {seeds}")
        loaded = [store.load_pretrained(project, cutoff, s, device) for s in seeds]
        # 集合に入れる特徴量は、読み込んだエンコーダの並び（＝そのリポジトリの一覧。pretrained_encoders/design.md §16.3・§16.4）
        features = list(loaded[0][3]["feature_names"])
        # 従来の 14 個は、チューニングなし（general）だけを計算する（pretrained_encoders/design.md §18.3。2026-12-24）
        windows = None if _is_selected() else []
        span_start = window_sweep.span_start_for(cs_R)
        if window_set == "extra":
            windows = extra_windows.extra_windows(prev_days)
            span_start = window_sweep.span_start_for(cs_R, windows.values())
            logger.info(f"確認用の窓長（1 つ前のリリース期間 {prev_days} 日）: {windows}")
        logger.info(f"--- {project} {version}（サイクル {cs_R.date()}〜{ce_R.date()} / "
                    f"学習データ開始 {span_start.date()}）---")
        day_sets = window_sweep.build_day_sets(feat_table, span_start, ce_R, features)
        eval_dates = [d for d in sorted(day_sets) if cs_R.date() <= d <= ce_R.date()]
        logger.info(f"評価日数: {len(eval_dates)} / 全日集合: {len(day_sets)}")

        variant.warn_if_exists(result_io.version_dir(project, version), f"{project} {version}")   # 上書きの警告（§17）
        pred_rows, metric_rows = [], []
        for seed_idx, (encoder, general_head, scaler, _cfg) in zip(seeds, loaded):
            pr, mr = window_sweep.run_sweep(day_sets, eval_dates, encoder, general_head, scaler,
                                            seed_idx, device, windows=windows)
            pred_rows.extend(pr)
            metric_rows.extend(mr)

        result_io.save_predictions(pred_rows, project, version, device=str(device))
        result_io.save_metrics(metric_rows, project, version)
        if window_set == "extra":
            result_io.save_windows(prev_days, windows, project, version)
        logger.info(f"保存: {result_io.version_dir(project, version)}")


def recompute(project: str, versions: list[str]) -> None:
    """生予測から指標テーブルを作り直す（モデル再実行なし）。"""
    for version in versions:
        try:
            pdf = result_io.load_predictions(project, version)
        except FileNotFoundError:
            logger.warning(f"predictions が無いためスキップ: {project} {version}")
            continue
        metric_rows = []
        for (day, window, seed), g in pdf.groupby(["day", "window", "seed"]):
            yt = g["y_true"].to_numpy(dtype=float)
            yp = g["score"].to_numpy(dtype=float)
            n_pos = int(yt.sum()); n_neg = int(len(yt) - yt.sum())
            mv = M.compute_day_metrics(yt, yp, constants.K_LIST, constants.CLASSIFY_THRESHOLD)
            row = {"day": day, "window": window, "seed": seed,
                   "n_pos_eval": n_pos, "n_neg_eval": n_neg,
                   "n_pos_train": np.nan, "n_neg_train": np.nan,
                   "missing": 0, "missing_reason": ""}
            row.update(mv)
            metric_rows.append(row)
        result_io.save_metrics(metric_rows, project, version)
        logger.info(f"再計算・保存: {result_io.version_dir(project, version)}")


def draw(project: str, versions: list[str], metric: str, windows, draw_general: bool) -> None:
    """保存済み metrics から 要約表＋バージョンごとの折れ線 を描く。"""
    table.build_and_save(project, versions, metric, constants.OUTPUT_ROOT / project / "summary")
    logger.info(f"要約表: {constants.OUTPUT_ROOT / project / 'summary'}")
    for version in versions:
        try:
            out = result_io.version_dir(project, version) / f"lines_{metric.replace('@', 'at')}.png"
            plotter.plot_version(project, version, metric, out, windows, draw_general)
            logger.info(f"折れ線: {out}")
        except FileNotFoundError:
            logger.warning(f"metrics が無いためスキップ: {project} {version}")


def rank(project: str, versions: list[str], metric: str) -> None:
    """保存済み metrics から 順位集計表（1位/最下位カウント）を出す（§11.3）。"""
    df, ndays = ranking.build_ranking(project, versions, metric)
    if not ndays.get("全体"):
        logger.warning(f"metrics が無い/空のためスキップ（先に --mode run が必要）: {project}")
        return
    path = rank_io.save_ranking(df, ndays, project, metric)
    logger.info(f"順位集計表: {path}")
    logger.info(f"対象日数: " + ", ".join(f"{k}={v}" for k, v in ndays.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description="lookback_window：チューニング窓長の調査")
    ap.add_argument("--mode", choices=["run", "plot", "recompute", "rank", "report", "select"], default="run",
                    help="report は 6 件をまとめた報告用の表（run・rank の後。design.md §11.4）。"
                         "select は --metric の要約表の平均が最良の窓長を report/selected_window.json に書く（plot の後。§17。2026-10-22）")
    ap.add_argument("--metric", default=constants.PLOT_METRIC_DEFAULT, help="描画する指標（既定 auc）")
    ap.add_argument("--n-seeds", type=int, default=None, help="使う事前学習 seed 数（既定 全部）")
    ap.add_argument("--windows", type=int, nargs="*", default=None, help="描く窓長（日）")
    ap.add_argument("--no-general", action="store_true", help="汎用ヘッド基準線を描かない")
    ap.add_argument("--project", default=None,
                    help="対象プロジェクト（未指定なら constants.PROJECTS の全プロジェクト。'all' も同義）")
    ap.add_argument("--versions", nargs="*", default=None,
                    help="対象バージョン（既定は PROJECTS の5版を使用。例 30.0.0）")
    variant.add_argument(ap)
    variant.add_feature_set_argument(ap)
    ap.add_argument("--window-set", choices=list(constants.WINDOW_SET_NAMES), default="main",
                    help="窓長の候補：main（本文の 6 通り。既定）／extra（確認用の長い固定日数と、リリース期間に対する割合。"
                         "--mode run --variant posw だけ。出力先は posw/extra/。design.md §20）")
    ap.add_argument("--workers", type=int, default=None,
                    help="リポジトリを並べて回す数（既定：CUDA なら --gpu-share から自動、Mac などは 1。design.md §17）")
    ap.add_argument("--gpu-share", type=float, default=parallel.DEFAULT_GPU_SHARE,
                    help="並べたプロセス全体で使ってよい GPU のメモリの割合（既定 0.25 ＝ 1/4。誰も使っていなければ 1.0 まで）")
    args = ap.parse_args()
    writing = args.mode in ("run", "recompute")                  # 書き込みをするモードは --variant 必須（design.md §17）
    v = variant.apply(variant.resolve(args.variant, writing), constants, feature_set=args.feature_set)
    if not _is_selected() and args.mode != "run":
        raise SystemExit("--feature-set old14 は --mode run だけで使えます（窓長ごとの値がないため、図・順位・窓長の選択はしない）")
    extra = args.window_set == "extra"
    if extra:
        if args.mode != "run" or v != variant.POSW or not _is_selected():
            raise SystemExit("--window-set extra は --mode run --variant posw --feature-set selected だけで使えます（design.md §20.5）")
        constants.OUTPUT_ROOT = constants.OUTPUT_ROOT / constants.EXTRA_DIRNAME      # 6 通りの結果を上書きしない

    # --project 未指定（または 'all'）なら constants.PROJECTS の全プロジェクトを順に回す
    if args.project in (None, "all"):
        projects = list(constants.PROJECTS.keys())
    else:
        projects = [args.project]
    if args.mode == "run":      # リポジトリごとに別々のプロセスで並べる（design.md §17。2026-10-22）
        if args.gpu_share > parallel.DEFAULT_GPU_SHARE:
            logger.warning(f"GPU のメモリを全体の {args.gpu_share:.0%} まで使います（既定の 1/4 を超えています）")
        w, frac = parallel.decide(len(projects), use_gpu=True, gpu_share=args.gpu_share, workers=args.workers)
        if w > 1:
            child = ["--mode", "run", "--variant", v, "--feature-set", args.feature_set, "--metric", args.metric,
                     "--window-set", args.window_set]
            if args.versions:
                child += ["--versions", *args.versions]
            if args.n_seeds:
                child += ["--n-seeds", str(args.n_seeds)]
            log_name = variant.log_name("lookback_window", v, args.feature_set) + ("_extra" if extra else "")
            failed = parallel.run_children("analysis.preliminary.lookback_window.main", projects, child, w, frac, log_name)
            sys.exit(1 if failed else 0)
        if frac is not None and not os.environ.get("RP_CUDA_MEMORY_FRACTION"):
            pre_constants.CUDA_MEMORY_FRACTION = frac           # 1 つで回すときは --gpu-share をそのまま使う
    if args.mode == "select":   # 重みあり版の窓長を自動で選ぶ（design.md §17。2026-10-22）
        from analysis.preliminary.lookback_window import select_best
        out = select_best.select(projects, args.metric, constants.OUTPUT_ROOT, constants.WINDOW_LABELS,
                                 lower_is_better=args.metric in constants.LOWER_IS_BETTER)
        logger.info(f"選んだ窓長: {out}" if out else "選べたリポジトリがありません（先に --mode run と --mode plot）")
        return
    if args.mode == "report":   # 6 件をまとめて 1 回（design.md §11.4。2026-10-21）
        from analysis.preliminary.lookback_window import report
        labels = [constants.WINDOW_LABELS.get(w, f"{w}d") for w in sorted(constants.WINDOWS_DAYS, reverse=True)]
        out = report.build_report(projects, args.metric, constants.OUTPUT_ROOT, labels,
                                  index_col="window", row_name="窓長",
                                  lower_is_better=args.metric in constants.LOWER_IS_BETTER)
        logger.info(f"報告用の表: {out}" if out else "報告用の表：結果がありません（先に --mode run と --mode rank）")
        return
    windows = args.windows if args.windows else None
    # 既定は constants.DRAW_GENERAL_DEFAULT に従う（None を渡すと plotter/table が定数を見る）。
    # --no-general が指定されたときだけ強制オフ。
    draw_general = False if args.no_general else None

    for project in projects:
        versions = args.versions if args.versions else constants.versions_for(project)
        logger.info(f"===== プロジェクト: {project}（{len(versions)}版）=====")
        if args.mode == "run":
            run(project, versions, args.n_seeds, args.window_set)
            if extra or not _is_selected():
                continue            # 確認用の窓長は結果を見てから表を決める（§20）。従来の 14 個は窓長ごとの値がない
            draw(project, versions, args.metric, windows, draw_general)
        elif args.mode == "recompute":
            recompute(project, versions)
            draw(project, versions, args.metric, windows, draw_general)
        elif args.mode == "rank":
            rank(project, versions, args.metric)
        else:  # plot
            draw(project, versions, args.metric, windows, draw_general)


if __name__ == "__main__":
    main()
