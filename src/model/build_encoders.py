"""事前学習エンコーダ＋汎用ヘッドの作成・保存（design.md）。

流れ（上から順に追える構成）:
  1. 締め切り（評価する版の 1 つ前のリリースの日の、前日の終わり）を決める（2026-12-23 改めた。design.md §17）
  2. feature_table の事前学習の表（プロジェクト開始 〜 最後の締め切り）から、締め切りまでの行を切り出して
     pretraining 集合を作る（特徴量はそのリポジトリの一覧 model_features(project)。design.md §16）
  3. N 個（seed 違い）のエンコーダ＋汎用ヘッドを事前学習して保存（保存済みの seed は飛ばし、上書きしない）

実行（2026-10-22：--variant が必須になった。posw ＝ 重みあり版、base ＝ 重みなし版。design.md §15.2）:
    python -m src.model.build_encoders --variant posw                    # PROJECTS の 6 件 × 5 版、各 N_REPEATS 個
    python -m src.model.build_encoders --variant posw --project qtbase --version 6.7.0   # 対象を絞る
    python -m src.model.build_encoders --variant posw --gpu-share 1.0     # GPU を全部使って並べる（サーバ）
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timedelta

import pandas as pd

from src.common.data_loader import load_release_dates
from src.model import set_builder
from src.features.feature_set import model_features
from src.model import store
from src.model import set_transformer as st
from src.common import settings as constants, parallel
from src.model import variant

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s",
                    stream=sys.stdout)
logger = logging.getLogger(__name__)


def _resolve_cutoff(rel_df: pd.DataFrame, project: str, version: str):
    """評価する版 version の事前学習の締め切り (datetime, ラベル) を返す（2026-12-22 改めた：版ごと。design.md §17.2）。

    ラベル = version の 1 つ前の版（settings.cutoff_for_version）。締め切りは、その版の release_date
    （major_releases_summary.csv ＝ rel_df。二重管理しない）の**前日の終わり**（2026-12-23 改めた。release_date は最初の評価日
    そのものなので、その日を事前学習に入れない）。前日の途中で Open になった行も全部入る。
    """
    label = constants.cutoff_for_version(project, version)
    row = rel_df[(rel_df["project"] == project) & (rel_df["version"] == label)]
    if row.empty:
        raise ValueError(f"cutoff リリースが見つかりません: {project} {label}")
    release = pd.to_datetime(row["release_date"].iloc[0]).to_pydatetime()
    return datetime(release.year, release.month, release.day) - timedelta(microseconds=1), label


def check_saved_ends(project: str, version: str, rel_df: pd.DataFrame | None = None) -> None:
    """その版の保存済みエンコーダが、全部今の決まりの締め切りで作られたことを確かめる（違えば止める。design.md §17.5。2026-12-23）。

    保存先の名前は締め切りを前日に改める前と同じなので、古いエンコーダを黙って使わないため。作るときと、下流が読む前に呼ぶ。
    """
    cutoff_dt, cutoff = _resolve_cutoff(load_release_dates() if rel_df is None else rel_df, project, version)
    bad = {}
    for k in store.list_seeds(project, cutoff):
        path = store._seed_dir(project, cutoff, k) / "config.json"
        if path.exists():                                   # ないものは途中で切れた保存（missing_seeds が「ない」と数える）
            end = json.loads(path.read_text(encoding="utf-8")).get("pretrain_end")
            if end != cutoff_dt.isoformat():
                bad[k] = end or "記録なし"
    if bad:
        raise RuntimeError(f"[{project} {version}] 保存済みのエンコーダの締め切りが今の決まり（{cutoff_dt.isoformat()}）と違います：seed {bad}。"
                           f"{store._cutoff_dir(project, cutoff)} を別の場所へ移してから、事前学習を作り直してください（design.md §17.5）")


def load_pretrain_table(project: str, rel_df: pd.DataFrame | None = None) -> dict:
    """事前学習の表（そのリポジトリの特徴量の列だけ。なければ作る。feature_table/design.md §2.6・§7.1）。"""
    from src.features.table import ensure_table
    return ensure_table(project, "pretrain", features=model_features(project, constants.ENCODER_FEATURE_SET), rel_df=rel_df)


def missing_seeds(project: str, cutoff: str, n: int) -> list[int]:
    """まだ保存していない seed の index（0..n-1 のうち）。config.json は最後に書くので、途中で切れた保存は「ない」と数える。"""
    done = [k for k in store.list_seeds(project, cutoff) if (store._seed_dir(project, cutoff, k) / "config.json").exists()]
    return [k for k in range(n) if k not in done]


def build_and_save(project: str, version: str, n: int | None = None, seed_indices=None, table: dict | None = None) -> list[int]:
    """評価する版 version のエンコーダ＋汎用ヘッドを作って保存する（2026-12-22 改めた：版ごと。design.md §17）。

    project: 対象プロジェクト（必須）。PROJECTS か OPENSTACK_PROJECTS に定義が必要。
    version: 評価する版（必須）。事前学習はデータの始まり 〜 その 1 つ前のリリースの日の前日の終わり。
    table：事前学習の表（渡さなければ読む。同じリポジトリの版を続けて作るとき、読み直さないため）。
    seed_indices を渡すと、その index(k) だけを作る（不足分の追加ビルド用）。
    未指定なら 0..n-1（n 既定 N_REPEATS）。
    返り値は、非有限で止まって保存しなかった seed の index（design.md §4。2026-10-20）。
    """
    if seed_indices is None:
        n = constants.N_REPEATS if n is None else n
        seed_indices = list(range(n))
    else:
        seed_indices = list(seed_indices)

    # 1. 締め切り
    rel_df = load_release_dates()
    device = st.resolve_device()
    logger.info(f"device = {device}")
    cutoff_dt, cutoff_label = _resolve_cutoff(rel_df, project, version)
    check_saved_ends(project, version, rel_df)

    # 2. pretraining 集合：feature_table の事前学習の表から作る（2026-10-18 改めた。design.md §2・feature_table/design.md §2.6・§2.9）。
    #    表がなければ作り、作った条件の指紋が違えば止める。build_records で全レコードをオブジェクトにしない（メモリのため）
    #    2026-12-22：表は最後の締め切りまであるので、この版の締め切りまでを切り出す（design.md §17.7）
    from src.features.sets import day_sets_until

    # そのリポジトリの一覧（なければ止める。design.md §16.1）。--feature-set old14 なら従来の 14 個（§18）
    features = model_features(project, constants.ENCODER_FEATURE_SET)
    tab = load_pretrain_table(project, rel_df) if table is None else table
    pre_sets = day_sets_until(tab, cutoff_dt, features=features, max_set_size=constants.MAX_SET_SIZE)
    del tab
    logger.info(f"[{project} {version}] 事前学習データ: 〜 {cutoff_dt.date()}（cutoff={cutoff_label}）。集合数: {len(pre_sets)}"
                f"（総レコード {set_builder.count_records(pre_sets)}、特徴量 {len(features)} 個）")
    scaler = st.Scaler.fit(pre_sets, len(features))

    # 3. 版の種類（2026-10-22。design.md §15.2・§15.3）：重みあり版は正例の重み w ＝ 負例 ÷ 正例（事前学習の区間の Change × 日）
    v = constants.ENCODER_VARIANT
    pos_weight = st.class_balance_weight(pre_sets) if v == variant.POSW else 1.0
    logger.info(f"版の種類：{v}（{variant.LABEL[v]}）・正例の重み w = {pos_weight:.4f}")
    already = [k for k in seed_indices if k in store.list_seeds(project, cutoff_label)]
    if already:
        logger.warning(f"[{project} {version}] 保存済みの seed{already} を上書きします（{store._cutoff_dir(project, cutoff_label)}）")

    # 4. 指定 index のエンコーダ＋汎用ヘッドを事前学習して保存
    #    2026-10-20：途中で非有限になった seed は保存せず記録して、次の seed へ進む（design.md §4 の NaN の点検）
    failed: list[int] = []
    for i, k in enumerate(seed_indices):
        seed = constants.RANDOM_SEED + k
        logger.info(f"事前学習 {i + 1}/{len(seed_indices)}（seed{k}, torch_seed={seed}）")
        try:
            enc, gh = st.pretrain(pre_sets, scaler, seed, device, pos_weight=pos_weight)
        except st.NonFiniteError as e:
            rec = store.save_nonfinite_record(project, cutoff_label, k, {"torch_seed": seed, **e.info})
            logger.error(f"[{project}] seed{k} は保存しません：{e}（記録：{rec}）")
            failed.append(k)
            continue
        out = store.save_pretrained(project, cutoff_label, k, enc, gh, scaler,
                                    {"torch_seed": seed, "device": str(device),    # 回した機械（design.md §14.5）
                                     "eval_version": version, "pretrain_end": cutoff_dt.isoformat(),   # 2026-12-22（§17）
                                     "variant": v, "pos_weight": pos_weight})      # 版の種類と正例の重み（§15.3。2026-10-22）
        logger.info(f"保存: {out}")

    logger.info("完了" if not failed else f"完了（非有限で保存しなかった seed：{failed}）")
    return failed


def build_project(project: str, versions: list[str] | None = None, n: int | None = None) -> dict[str, list[int]]:
    """1 リポジトリの、評価する版ごとの事前学習（design.md §17）。保存済みの seed は飛ばす（上書きしない）。

    返り値は {版 -> 非有限で保存しなかった seed}。作り直すときは、先に古いエンコーダを別の場所へ退避する。
    """
    n = constants.N_REPEATS if n is None else n
    known = list(constants.project_config(project)["versions"])
    unknown = [v for v in (versions or []) if v not in known]
    if unknown:
        raise ValueError(f"[{project}] 評価する版ではありません: {unknown}（{known}）")
    todo = {}
    rel_df = load_release_dates()
    for v in (versions or known):            # 回し始める前に全版を確かめる（途中の版で止まらないように）
        check_saved_ends(project, v, rel_df)
    for v in (versions or known):
        cutoff = constants.cutoff_for_version(project, v)
        need = missing_seeds(project, cutoff, n)
        logger.info(f"[{project} {v}] 締め {cutoff}：作る seed {need}（保存済みは飛ばす）")
        if need:
            todo[v] = need
    failed: dict[str, list[int]] = {}
    if not todo:
        return failed
    table = load_pretrain_table(project)
    for v, need in todo.items():
        bad = build_and_save(project, v, seed_indices=need, table=table)
        if bad:
            failed[v] = bad
    return failed


def main() -> None:
    ap = argparse.ArgumentParser(description="事前学習エンコーダ＋汎用ヘッドの作成・保存")
    ap.add_argument("--project", default=None,
                    help="対象プロジェクト（未指定なら constants.PROJECTS の全プロジェクトを順に。'all' も同義）")
    ap.add_argument("--version", nargs="*", default=None,
                    help="評価する版（既定は 5 版。締めはその 1 つ前のリリースの前日。design.md §17）")
    ap.add_argument("--n", type=int, default=None,
                    help="版ごとに作るエンコーダ数（既定 constants.N_REPEATS）")
    variant.add_argument(ap)
    variant.add_feature_set_argument(ap)
    ap.add_argument("--workers", type=int, default=None,
                    help="リポジトリを並べて回す数（既定：CUDA なら --gpu-share から自動、Mac などは 1。design.md §14.7・§15.6）")
    ap.add_argument("--gpu-share", type=float, default=parallel.DEFAULT_GPU_SHARE,
                    help="並べたプロセス全体で使ってよい GPU のメモリの割合（既定 0.25 ＝ 1/4。誰も使っていなければ 1.0 まで）")
    args = ap.parse_args()
    # 事前学習は書き込みをするので --variant 必須（§15.2）
    v = variant.apply(variant.resolve(args.variant, writing=True), feature_set=args.feature_set)
    projects = list(constants.PROJECTS) if args.project in (None, "all") else [args.project]
    if args.version and len(projects) > 1:
        raise SystemExit("--version は --project で 1 件に絞ったときだけ使えます")
    if args.gpu_share > parallel.DEFAULT_GPU_SHARE:
        logger.warning(f"GPU のメモリを全体の {args.gpu_share:.0%} まで使います（既定の 1/4 を超えています）")
    w, frac = parallel.decide(len(projects), use_gpu=True, gpu_share=args.gpu_share, workers=args.workers)
    if w > 1:                   # リポジトリごとに別々のプロセスで並べる（§15.6）。子は --project 1 件・--workers 1 で同じ入口を呼ぶ
        child = ["--variant", v, "--feature-set", args.feature_set] + (["--n", str(args.n)] if args.n else [])
        bad = parallel.run_children("src.model.build_encoders", projects,
                                    child, w, frac, variant.log_name("pretrained_encoders", v, args.feature_set))
        sys.exit(1 if bad else 0)
    if frac is not None and not os.environ.get("RP_CUDA_MEMORY_FRACTION"):
        constants.CUDA_MEMORY_FRACTION = frac                   # 1 つで回すときは --gpu-share をそのまま使う
    failed: dict[str, dict] = {}
    for project in projects:
        logger.info(f"===== プロジェクト: {project} =====")
        bad = build_project(project, args.version, args.n)
        if bad:
            failed[project] = bad
    if failed:   # 止めずに全部回したうえで、飛ばしたものを最後にまとめて知らせる（design.md §4）
        logger.error(f"非有限で保存しなかった seed：{failed}（記録は <OUTPUT>/<project>/cutoff_<cutoff>/seed<k>_nonfinite.json）")
        sys.exit(1)


if __name__ == "__main__":
    main()
