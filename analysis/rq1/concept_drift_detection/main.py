"""RQ1 時期のずれ × 評価日の精度表：オーケストレーション（design.md §17。2026-12-22 に 2 つの軸を日単位へ改めた）。

モード:
  --mode run（既定） : 精度表を計算して保存する（サーバ）
  --mode smooth      : 保存済みの seed 中央値をならす（R の mgcv。Mac）
  --mode plot        : 保存済みから図を描く（計算し直さない。Mac）

実行（run は --variant 必須。posw ＝ 重みあり版の出力は concept_drift_detection/posw/ の下。design.md §15）:
    python -m analysis.rq1.concept_drift_detection.main --variant posw --gpu-share 1.0
    python -m ...main --variant posw --project qtbase --version 6.10.0     # 1 版だけ
    python -m ...main --mode smooth
    python -m ...main --mode plot

run の流れ（版ごと）:
  1. その版のエンコーダ＋汎用ヘッド（1 つ前のリリースで締めたもの）を load（不足 seed は自動作成。§17.2）
  2. 評価期間の表から、必要な範囲（§17.4）を日ごとの集合に切り出す
  3. 全評価日 [cs, ce − 1] × ずれ 0 〜 2 L_v − 1 日の精度を計算（daily_table）
  4. 日ごとの指標・精度表・seed 中央値・probe を保存（出力の一覧は result_writer と probe_store）
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import timedelta
from pathlib import Path

from src.common.data_loader import load_release_dates
from analysis.rq1.concept_drift_detection import binning, daily_table
from analysis.rq1.concept_drift_detection import probe_store, result_writer
from analysis.rq1.concept_drift_detection import constants, parallel
from src.model import build_encoders
from src.features.feature_set import model_features
from src.model import store
from src.model import set_transformer as st
from src.common import settings as pre_constants
from src.model import variant

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                    stream=sys.stdout)
logger = logging.getLogger(__name__)


def _resolve_encoders(project: str, version: str, device):
    """その版の (encoder, general_head) を N_REPEATS 個 load する（不足は自動作成）。返り値は (エンコーダの列, scaler, seed の列)。

    scaler は全 seed で同一（同じ事前学習データで fit）なので先頭のものを共有で使う。
    """
    cutoff = constants.cutoff_for(project, version)
    build_encoders.check_saved_ends(project, version)      # 締めが今の決まりと違う古いエンコーダなら止める（2026-12-23）
    saved = store.list_seeds(project, cutoff)
    target = constants.N_REPEATS
    missing = [k for k in range(target) if k not in saved]
    # 2026-10-22：重みあり版でも足りなければその場で作る（本人判断。今の版の種類のまま build_and_save が作る。
    # 並べて回している最中は GPU のメモリの前提が小さいので、足りなければ CUDA のメモリ不足で止まる。design.md §15）
    if missing:
        logger.info(f"事前学習モデルが不足（保存 {len(saved)} / 要求 {target}、{project} cutoff={cutoff}）。不足 seed{missing} を作成します…")
        build_encoders.build_and_save(project=project, version=version, seed_indices=missing)
        saved = store.list_seeds(project, cutoff)
    seeds = saved[:target]
    if not seeds:
        raise RuntimeError(f"[{project} {version}] 使えるエンコーダがありません（cutoff={cutoff}）")
    encoders, scaler = [], None
    for s in seeds:
        enc, gh, sc, _cfg = store.load_pretrained(project, cutoff, s, device)
        encoders.append((enc, gh))
        if scaler is None:
            scaler = sc
    logger.info(f"[{project} {version}] エンコーダ：cutoff={cutoff}、seed {seeds}")
    return encoders, scaler, seeds


def _check_table_start(table: dict, oldest, project: str, version: str) -> None:
    """評価期間の表が、最も古い学習の日まで遡っているかを確かめる（足りないまま、深いずれを黙って欠けにしないため）。"""
    first = table["t"].min().astype("datetime64[D]").tolist()
    if first > oldest:
        raise RuntimeError(f"[{project} {version}] 評価期間の表の始まり（{first}）が、必要な最も古い日（{oldest}）より後です。"
                           f"表を作り直してください（feature_table/design.md §7.2）")


def analyze(table, rel_df, project, versions, out_root):
    """1 プロジェクトの全リリースを計算して保存する。table は feature_table の評価期間の表。"""
    from src.features.sets import day_sets_from_table

    out_root = Path(out_root)
    device = st.resolve_device()
    logger.info(f"device = {device}")
    model_name = constants.MODEL_NAME[0]
    window = constants.window_for(project)      # リポジトリごとに 1 つ（窓長の調査で選んだもの）

    for version in versions:
        try:
            cs_R, ce_R, _cs_prev = binning.target_cycles(rel_df, project, version)
        except ValueError as e:
            logger.warning(f"スキップ [{project} {version}]: {e}")
            continue
        aligned = constants.BIN_DAY_ALIGNED
        eval_days = binning.evaluation_days(cs_R, ce_R, aligned)
        cycle_len = len(eval_days)
        depth = constants.depth_for(cycle_len)
        oldest = eval_days[0] - timedelta(days=depth + window - 1)
        logger.info(f"--- {project} {version}（周期 {eval_days[0]}〜{eval_days[-1]}・{cycle_len} 日 / ずれ 0〜{depth - 1} 日 / "
                    f"窓長 {window} 日 / 最も古い学習の日 {oldest}）---")
        _check_table_start(table, oldest, project, version)

        encoders, scaler, seeds = _resolve_encoders(project, version, device)
        # 特徴量はそのリポジトリの一覧（load_pretrained が、保存したエンコーダの並びと同じことを確かめ済み）
        rec_start = binning.record_start_daily(cs_R, window, depth, constants.RECORD_MARGIN_DAYS, aligned)
        day_sets = {s.t.date(): s for s in day_sets_from_table(table, rec_start, ce_R, features=model_features(project),
                                                                 max_set_size=constants.MAX_SET_SIZE)}
        cutoff = constants.cutoff_for(project, version)
        probes = probe_store.ProbeStore(out_root, project, window, cutoff) if constants.SAVE_PROBES else None
        res = daily_table.build_daily(day_sets, eval_days, encoders=encoders, scaler=scaler, seeds=seeds,
                                      window_days=window, depth=depth, device=device,
                                      probe_sink=(probes.sink() if probes else None))

        base = out_root / project / model_name / version
        variant.warn_if_exists(base, f"{project} {version}")          # 上書きの警告（design.md §15）
        meta = {"project": project, "version": version, "model": model_name, "cutoff": cutoff,
                "seeds": list(seeds), "device": str(device),          # 回した機械（pretrained_encoders/design.md §14.5）
                "variant": pre_constants.ENCODER_VARIANT, "window_days": window,
                "cycle_start": eval_days[0].isoformat(), "cycle_days": cycle_len, "depth_days": depth,
                "previous_releases": [d.isoformat() for d in binning.previous_releases(
                    rel_df, project, ce_R, eval_days[0] - timedelta(days=depth), aligned)]}
        result_writer.write_seed_median(res, meta, base)
        result_writer.write_tables(res, cycle_len, base)
        path = result_writer.write_daily_metrics(res, meta, base)
        if probes is not None:
            probes.save()
        logger.info(f"保存: {path.parent}")


def _targets(projects, versions) -> list[tuple[str, list[str]]]:
    """(プロジェクト, 版の列)。versions を渡すと、その project にある版だけに絞る。"""
    out = []
    for project in (projects or constants.PROJECTS):
        if not constants.is_known(project):   # OpenStack は OPENSTACK_PROJECTS から名前で引ける
            logger.warning(f"スキップ（未知のプロジェクト）: {project}")
            continue
        vs = [v for v in constants.versions_for(project) if not versions or v in set(versions)]
        if not vs:
            logger.warning(f"スキップ（該当する版なし）: {project}")
            continue
        out.append((project, vs))
    return out


def run(projects=None, versions=None) -> None:
    from src.features.table import ensure_table

    rel_df = load_release_dates()
    for project, vs in _targets(projects, versions):
        logger.info(f"===== プロジェクト: {project}（版 {', '.join(vs)}）=====")
        # 特徴量は feature_table の評価期間の表から読む（feature_table/design.md §2.6・§7.2）
        table = ensure_table(project, "eval", rel_df=rel_df)
        analyze(table, rel_df, project, vs, constants.OUTPUT_ROOT)


def _saved_versions(projects, versions):
    """保存済みの (プロジェクト, 版, フォルダ)。ないものは知らせて飛ばす。"""
    for project, vs in _targets(projects, versions):
        for v in vs:
            d = constants.OUTPUT_ROOT / project / constants.MODEL_NAME[0] / v
            if (d / result_writer.MEDIAN_FILE).exists():
                yield project, v, d
            else:
                logger.warning(f"結果がないのでスキップ: {d / result_writer.MEDIAN_FILE}")


def smooth(projects=None, versions=None, metrics=None, k=constants.SMOOTH_K) -> int:
    """保存済みの seed 中央値をならす。返り値はならした数。"""
    from analysis.rq1.concept_drift_detection import smoothing

    n = 0
    for project, v, d in _saved_versions(projects, versions):
        for m in (metrics or constants.SMOOTH_METRICS):
            info = smoothing.smooth_version(d, m, k)
            logger.info(f"[{project} {v}] {m} をならした（{info['elapsed_sec'][0]:.1f} 秒・自由度 {info['edf'][0]:.1f}・"
                        f"k-index {info['k_check']['k_index'][0]:.3f}）")
            n += 1
    return n


def plot(projects=None, versions=None, metrics=None, value_range=constants.COLOR_RANGE) -> int:
    """保存済みから図を描く。返り値は描いた枚数。"""
    from analysis.rq1.concept_drift_detection import plotter

    n = 0
    for project, v, d in _saved_versions(projects, versions):
        paths = plotter.plot_version(d, metrics, value_range)
        logger.info(f"[{project} {v}] 図 {len(paths)} 枚: {d / 'figures'}")
        n += len(paths)
    return n


def _parse_args():
    ap = argparse.ArgumentParser(description="RQ1：時期のずれ × 評価日の精度表（日単位）")
    ap.add_argument("--mode", choices=["run", "smooth", "plot"], default="run",
                    help="smooth は保存済みの表をならす（R の mgcv）。plot は図だけを描く（どちらも計算し直さない）")
    ap.add_argument("--project", nargs="*", default=None,
                    help="対象プロジェクト（既定 constants.PROJECTS 全部）")
    ap.add_argument("--version", nargs="*", default=None,
                    help="対象の版ラベル（既定 その project の 5 版全部）")
    ap.add_argument("--metric", nargs="*", default=None,
                    help="smooth・plot の指標（既定は auc・recall@pos・f1_plugin）")
    ap.add_argument("--k-day", type=int, default=constants.SMOOTH_K[0], help="smooth の基底の数（評価日の軸）")
    ap.add_argument("--k-shift", type=int, default=constants.SMOOTH_K[1], help="smooth の基底の数（ずれの軸）")
    ap.add_argument("--vmin", type=float, default=constants.COLOR_RANGE[0], help="plot の色の下端")
    ap.add_argument("--vmax", type=float, default=constants.COLOR_RANGE[1], help="plot の色の上端")
    ap.add_argument("--workers", type=int, default=None,
                    help="リポジトリを並べて回す数（既定：CUDA なら --gpu-share から自動、Mac などは 1。pretrained_encoders/design.md §14.7）")
    ap.add_argument("--gpu-share", type=float, default=parallel.DEFAULT_GPU_SHARE,
                    help="並べたプロセス全体で使ってよい GPU のメモリの割合（既定 0.25 ＝ 1/4。誰も使っていなければ 1.0 まで）")
    variant.add_argument(ap)
    return ap.parse_args()


def main() -> None:
    """2026-10-21：CUDA の機械ではリポジトリごとに別々のプロセスで並べて回す（pretrained_encoders/design.md §14.7）。"""
    args = _parse_args()
    # run は --variant 必須（上書きを防ぐ）。smooth・plot は省略すると重みあり版（design.md §15）
    v = variant.apply(variant.resolve(args.variant, writing=(args.mode == "run")), constants)
    projects = list(args.project) if args.project else list(constants.PROJECTS)
    if args.mode == "smooth":
        logger.info(f"ならした数: {smooth(projects, args.version, args.metric, (args.k_day, args.k_shift))}")
        return
    if args.mode == "plot":
        logger.info(f"図を描いた枚数: {plot(projects, args.version, args.metric, (args.vmin, args.vmax))}")
        return
    if args.gpu_share > parallel.DEFAULT_GPU_SHARE:
        logger.warning(f"GPU のメモリを全体の {args.gpu_share:.0%} まで使います（既定の 1/4 を超えています）")
    w, frac = parallel.decide(len(projects), use_gpu=True, gpu_share=args.gpu_share, workers=args.workers)
    if w > 1:
        child = ["--variant", v] + (["--version", *args.version] if args.version else [])
        failed = parallel.run_children("analysis.rq1.concept_drift_detection.main", projects,
                                       child, w, frac, variant.log_name("concept_drift_detection", v))
        sys.exit(1 if failed else 0)
    if frac is not None and not os.environ.get("RP_CUDA_MEMORY_FRACTION"):
        pre_constants.CUDA_MEMORY_FRACTION = frac
    run(projects=projects, versions=args.version)


if __name__ == "__main__":
    main()
