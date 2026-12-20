"""レビュー優先順位ドリフト検出（Phase1 / 距離×時期行列の分析）: オーケストレーション（design.md）。

実行（2026-10-22：run は --variant 必須。posw ＝ 重みあり版の出力は concept_drift_detection/posw/ の下。design.md §15）:
    python -m src.analysis.preliminary_analysis.concept_drift_detection.main --variant posw --gpu-share 1.0
    python -m ...main --project keystone                  # 1 プロジェクトだけ
    python -m ...main --project nova --version 30.0.0     # 1 版だけ

  Change の読み込みは nova で 3.2GB・約 5.5 分かかるので、**プロジェクトごとに回す**。
  「各プロジェクトの最新版だけ先に確認する」なら `--version` で最新版を指定して 6 回回す。

流れ（上から順に追える構成）:
  1. データ読み込み（release_dates と、feature_table の評価期間の表。2026-10-18 改めた：Change の JSON からレコードを作らない）
  2. 事前学習エンコーダ＋汎用ヘッドを pretrained_encoders から load（不足 seed は自動作成。§6.1）
  3. 各対象リリースで:
       レコード生成（範囲は §4.4 で逆算）→ 日ごとの集合 → 位置（列）の割当（§4.3）
       → 距離×位置行列（probe / 汎用ヘッド / 差分）を**日次スライド学習**で構築（§4.1, §6.2, §8.3）
       → ドリフト検定（§8.2）→ 保存・作図（N×N ヒートマップ。§10）
  4. probe を保存（版に依存しないのでプロジェクト単位でまとめて 1 回。特徴量の寄与度分析用。§6.7）
出力: <project>/<model>/<version>/{probe,general,diff}/<metric>/ ＋ daily_metrics ＋ summary
      ＋ <project>/probes/w<窓長>/seed<k>.npz。
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.analysis.background_problem.common.data_loader import load_changes, load_release_dates
from src.analysis.preliminary_analysis.concept_drift_detection.dataset import binning
from src.analysis.preliminary_analysis.concept_drift_detection.evaluation import (
    drift_detector, drift_matrix, metrics,
)
from src.analysis.preliminary_analysis.concept_drift_detection.io import probe_store, result_writer
from src.analysis.preliminary_analysis.concept_drift_detection.utils import constants, parallel
from src.analysis.preliminary_analysis.concept_drift_detection.visualization import plotter
from src.analysis.preliminary_analysis.pretrained_encoders import build_encoders
from src.analysis.preliminary_analysis.pretrained_encoders.dataset import record_builder, set_builder
from src.analysis.preliminary_analysis.pretrained_encoders.features import feature_builder
from src.analysis.preliminary_analysis.pretrained_encoders.features.feature_set import model_features
from src.analysis.preliminary_analysis.pretrained_encoders.io import store
from src.analysis.preliminary_analysis.pretrained_encoders.model import set_transformer as st
from src.analysis.preliminary_analysis.pretrained_encoders.utils import constants as pre_constants
from src.analysis.preliminary_analysis.pretrained_encoders.utils import variant
from src.utils.bot_detection import BotDetector, host_of

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                    stream=sys.stdout)
logger = logging.getLogger(__name__)


def _resolve_encoders(project: str, device):
    """pretrained_encoders から N_REPEATS 個の (encoder, general_head) を load（不足は自動作成）。

    scaler は全 seed で同一（同じ事前学習データで fit）なので先頭のものを共有で使う。
    cutoff は project ごとに異なる（constants.PROJECTS）。
    """
    cutoff = constants.cutoff_for(project)
    saved = store.list_seeds(project, cutoff)
    target = constants.N_REPEATS
    missing = [k for k in range(target) if k not in saved]
    # 2026-10-22：重みあり版でも足りなければその場で作る（本人判断。今の版の種類のまま build_and_save が作る。
    # 並べて回している最中は GPU のメモリの前提が小さいので、足りなければ CUDA のメモリ不足で止まる。design.md §15）
    if missing:
        logger.info(f"事前学習モデルが不足（保存 {len(saved)} / 要求 {target}）。不足 seed{missing} を作成します…")
        build_encoders.build_and_save(project=project, seed_indices=missing)
        saved = store.list_seeds(project, cutoff)
    seeds = saved[:target]
    encoders, scaler = [], None
    for s in seeds:
        enc, gh, sc, _cfg = store.load_pretrained(project, cutoff, s, device)
        encoders.append((enc, gh))
        if scaler is None:
            scaler = sc
    logger.info(f"load したエンコーダ数: {len(encoders)}（seed={seeds}）")
    return encoders, scaler


def _should_plot(metric: str) -> bool:
    """この指標のヒートマップを描くか（既定は AUC のみ。差分 '*_diff' も base で判定）。"""
    base = metric[:-5] if metric.endswith("_diff") else metric
    return base in constants.PLOT_METRICS


def _save_kind(res_by_metric: dict, base_dir: Path, meta: dict) -> None:
    """probe/general/diff いずれかの {metric: MatrixResult} を保存（全指標）・作図（PLOT_METRICS のみ）。"""
    for m, mr in res_by_metric.items():
        out = base_dir / m
        result_writer.write_matrix(mr, meta, out)
        if _should_plot(m):
            plotter.plot_all(mr, out, constants.PLOT_DPI)


def analyze(table, rel_df, project, versions, out_root):
    """1 プロジェクトの全リリースを実行して出力する（テスト可能なコア）。

    table：feature_table の評価期間の表（2026-10-18 改めた。design.md §3。各版の §4.4 の範囲を切り出して集合を作る）。
    """
    from src.analysis.preliminary_analysis.feature_table.build.sets import day_sets_from_table

    out_root = Path(out_root)
    device = st.resolve_device()
    logger.info(f"device = {device}")
    model_name = constants.MODEL_NAME[0]

    # 2. 事前学習エンコーダ＋汎用ヘッドを load（不足は自動作成）
    encoders, scaler = _resolve_encoders(project, device)

    metric_names = metrics.metric_columns(constants.K_LIST)
    summary = {m: [] for m in constants.PLOT_METRICS}
    # 窓長・刻みは project ごと（§4.2。窓長の調査で選んだ最良窓に基づく）。格子サイズは版ごと
    window = constants.window_for(project)
    step = constants.step_for(project)
    thirds = constants.fraction_grid()          # 重みあり版は 3 × 3（§15。刻みは版ごとに周期 ÷ 3 で決め直す）
    merged_daily: list = []                     # 5 版をまとめた表の材料（重みあり版。§15）
    # probe は版に依存しないので、プロジェクト単位で集めて最後に 1 回書く（§6.7）
    probes = probe_store.ProbeStore(out_root, project, window) if constants.SAVE_PROBES else None
    for version in versions:
        try:
            cs_R, ce_R, _cs_prev = binning.target_cycles(rel_df, project, version)
        except ValueError as e:
            logger.warning(f"スキップ [{project} {version}]: {e}")
            continue
        # 格子サイズ N_v ＝ ⌈サイクル長 ÷ 刻み⌉（列の幅は刻みで固定。§4.2）
        cycle_len = binning.cycle_days(cs_R, ce_R, constants.BIN_DAY_ALIGNED)
        if thirds:      # 重みあり版：周期を 3 等分した 3 × 3、刻み ＝ 周期 ÷ 3（版ごと。§15。2026-10-22）
            grid = constants.FRACTION_PARTS
            step = binning.fraction_step(cycle_len, grid)
            rec_start = binning.record_start_fraction(ce_R, cycle_len, window, step, grid,
                                                      constants.RECORD_MARGIN_DAYS, constants.BIN_DAY_ALIGNED)
        else:
            grid = constants.grid_for(project, cycle_len)
            # 3. レコード生成（範囲は §4.4 で逆算）→ 日ごとの集合 → 位置（列）の割当
            rec_start = binning.record_start(ce_R, window, step, grid, constants.RECORD_MARGIN_DAYS,
                                             constants.BIN_DAY_ALIGNED)
        logger.info(f"格子: {grid}×{grid}（サイクル {cycle_len} 日・窓長 {window} 日・刻み {step} 日・"
                    f"評価 {cycle_len if thirds else step * grid} 日）")
        logger.info(f"--- {project} {version}（サイクル {cs_R.date()}〜{ce_R.date()} / "
                    f"レコード生成 {rec_start.date()} から）---")
        # 特徴量はそのリポジトリの一覧（load_pretrained が保存したエンコーダの並びと同じことを確かめ済み。
        # pretrained_encoders/design.md §16.4。2026-12-16）
        day_sets = {s.t.date(): s for s in day_sets_from_table(table, rec_start, ce_R,
                                                                 features=model_features(project),
                                                                 max_set_size=constants.MAX_SET_SIZE)}
        positions = (binning.position_by_fraction(ce_R, cycle_len, grid, constants.BIN_DAY_ALIGNED) if thirds
                     else binning.position_of_days(ce_R, step, grid, constants.BIN_DAY_ALIGNED))
        eval_dates = [d for d in sorted(day_sets) if d in positions]
        logger.info(f"評価日数: {len(eval_dates)} / 全日集合: {len(day_sets)}")

        # 距離×位置行列（probe / 汎用 / 差分）を日次スライド学習で構築
        daily_sink = [] if constants.SAVE_DAILY_METRICS else None
        res = drift_matrix.build_matrices(day_sets, eval_dates, positions,
                                          encoders=encoders, scaler=scaler, grid=grid,
                                          window_days=window, step_days=step,
                                          daily_sink=daily_sink,
                                          probe_sink=(probes.sink() if probes else None))

        base = out_root / project / model_name / version
        variant.warn_if_exists(base, f"{project} {version}")          # 上書きの警告（design.md §15。2026-10-22）
        meta = {"project": project, "version": version, "model": model_name,
                "n_repeats": len(encoders), "device": str(device),   # 回した機械（pretrained_encoders/design.md §14.5）
                "variant": pre_constants.ENCODER_VARIANT}            # 版の種類（2026-10-22）
        _save_kind(res["probe"], base / "probe", meta)
        _save_kind(res["general"], base / "general", meta)
        _save_kind(res["diff"], base / "diff", meta)

        # ドリフト検定は主指標（PLOT_METRICS）の probe 行列に対して実施（§8.2）。重みあり版の 3 × 3 ではかけない（§15。2026-10-22）
        for m in ([] if thirds else constants.PLOT_METRICS):
            mr = res["probe"].get(m)
            if mr is None:
                continue
            dr = drift_detector.detect_drift(mr, constants.PERMUTATION_N, constants.SIGNIFICANCE)
            result_writer.write_drift_test(dr, base / "probe" / m)
            summary[m].append({"version": version, "drift_exists": dr["drift_exists"],
                               "min_p_value": dr["min_p_value"]})

        # (評価日, 距離, seed) ごとの指標を保存（位置のまとめ直し用。§10）
        if daily_sink is not None:
            path = result_writer.write_daily_metrics(daily_sink, {**meta, "grid": grid,
                                                                  "window_days": window,
                                                                  "step_days": step}, base)
            logger.info(f"日次指標を保存: {path}（{len(daily_sink)} 行）")
            if thirds:
                merged_daily.extend(daily_sink)

    # 5 版をまとめた 3 × 3（重みあり版。全評価日の平均 ± 標準偏差。§15。2026-10-22）
    if thirds and merged_daily:
        import pandas as pd
        from src.analysis.preliminary_analysis.concept_drift_detection.evaluation.merge_versions import merge_versions
        merged = merge_versions(pd.DataFrame(merged_daily), constants.FRACTION_PARTS, metric_names)
        mbase = out_root / project / model_name / constants.MERGED_DIRNAME
        mmeta = {"project": project, "version": "all_versions", "versions": list(versions), "model": model_name,
                 "n_repeats": len(encoders), "device": str(device), "variant": pre_constants.ENCODER_VARIANT}
        for kind in ("probe", "general", "diff"):
            _save_kind(merged[kind], mbase / kind, mmeta)
        logger.info(f"5 版をまとめた表: {mbase}")

    # probe を保存（特徴量の寄与度分析用。版をまたいで集めたものを 1 回で書く。§6.7）
    if probes is not None:
        probes.save()

    # リリース横断の本数集計（§8.2）
    for m, per_version in summary.items():
        if per_version:
            result_writer.write_summary(per_version, {"project": project, "model": model_name, "metric": m},
                                        out_root / project / model_name / "summary" / m)


def run(projects=None, versions=None) -> None:
    """constants.PROJECTS の全プロジェクト×5版を実行する（§2）。

    projects : 対象プロジェクト名の列（None なら constants.PROJECTS 全部）
    versions : 対象版ラベルの列（None ならその project の 5 版全部）。指定した版のうち
               その project に存在するものだけを回す。
    """
    rel_df = load_release_dates()
    targets = list(projects) if projects else list(constants.PROJECTS)
    for project in targets:
        if not constants.is_known(project):   # OpenStack は OPENSTACK_PROJECTS から名前で引ける
            logger.warning(f"スキップ（未知のプロジェクト）: {project}")
            continue
        vs = constants.versions_for(project)
        if versions:
            vs = [v for v in vs if v in set(versions)]
            if not vs:
                logger.warning(f"スキップ（該当する版なし）: {project}")
                continue
        logger.info(f"===== プロジェクト: {project}（版 {', '.join(vs)}）=====")
        # 特徴量は feature_table の評価期間の表から読む（なければ作り、指紋が違えば止める。feature_table/design.md §2.6）
        from src.analysis.preliminary_analysis.feature_table.build import ensure_table
        table = ensure_table(project, "eval", rel_df=rel_df)
        analyze(table, rel_df, project, vs, constants.OUTPUT_ROOT)


def redraw(projects=None, versions=None) -> int:
    """保存済みの drift_matrix.json から図だけを描き直す（計算し直さない。design.md §10。2026-10-21）。描いた枚数のまとまりの数を返す。"""
    targets = list(projects) if projects else list(constants.PROJECTS)
    n = 0
    for project in targets:
        vs = constants.versions_for(project)
        if versions:
            vs = [v for v in vs if v in set(versions)]
        if constants.fraction_grid() and not versions:
            vs = vs + [constants.MERGED_DIRNAME]          # 重みあり版は 5 版をまとめた表も描き直す（§15。2026-10-22）
        for v in vs:
            base = constants.OUTPUT_ROOT / project / constants.MODEL_NAME[0] / v
            for kind in ("probe", "general", "diff"):
                for m in constants.PLOT_METRICS:
                    path = base / kind / m / "drift_matrix.json"
                    if not path.exists():
                        logger.warning(f"結果がないのでスキップ: {path}")
                        continue
                    plotter.plot_all(result_writer.load_matrix(path), path.parent, constants.PLOT_DPI)
                    n += 1
            logger.info(f"描き直し: {base}")
    return n


def _parse_args():
    ap = argparse.ArgumentParser(description="距離×時期行列の分析：距離×時期行列（日次スライド学習）")
    ap.add_argument("--mode", choices=["run", "plot"], default="run",
                    help="plot は保存済みの json から図だけを描き直す（計算し直さない。2026-10-21）")
    ap.add_argument("--project", nargs="*", default=None,
                    help="対象プロジェクト（既定 constants.PROJECTS 全部）")
    ap.add_argument("--version", nargs="*", default=None,
                    help="対象の版ラベル（既定 その project の 5 版全部）")
    ap.add_argument("--workers", type=int, default=None,
                    help="リポジトリを並べて回す数（既定：CUDA なら --gpu-share から自動、Mac などは 1。pretrained_encoders/design.md §14.7）")
    ap.add_argument("--gpu-share", type=float, default=parallel.DEFAULT_GPU_SHARE,
                    help="並べたプロセス全体で使ってよい GPU のメモリの割合（既定 0.25 ＝ 1/4。誰も使っていなければ 1.0 まで）")
    variant.add_argument(ap)
    return ap.parse_args()


def main() -> None:
    """2026-10-21：CUDA の機械ではリポジトリごとに別々のプロセスで並べて回す（pretrained_encoders/design.md §14.7）。"""
    import os

    args = _parse_args()
    # 2026-10-22：run は --variant 必須（上書きを防ぐ）。plot は省略すると重みあり版（design.md §15）
    v = variant.apply(variant.resolve(args.variant, writing=(args.mode == "run")), constants)
    projects = list(args.project) if args.project else list(constants.PROJECTS)
    if args.mode == "plot":
        logger.info(f"図を描き直しました: {redraw(projects, args.version)} まとまり")
        return
    if args.gpu_share > parallel.DEFAULT_GPU_SHARE:
        logger.warning(f"GPU のメモリを全体の {args.gpu_share:.0%} まで使います（既定の 1/4 を超えています）")
    w, frac = parallel.decide(len(projects), use_gpu=True, gpu_share=args.gpu_share, workers=args.workers)
    if w > 1:
        child = ["--variant", v] + (["--version", *args.version] if args.version else [])
        failed = parallel.run_children("src.analysis.preliminary_analysis.concept_drift_detection.main", projects,
                                       child, w, frac, variant.log_name("concept_drift_detection", v))
        sys.exit(1 if failed else 0)
    if frac is not None and not os.environ.get("RP_CUDA_MEMORY_FRACTION"):
        pre_constants.CUDA_MEMORY_FRACTION = frac
    run(projects=projects, versions=args.version)


if __name__ == "__main__":
    main()
