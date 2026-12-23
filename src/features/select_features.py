"""特徴量を選び直す（design.md §3.5）。事前学習の表と評価期間の表（build/）を先に作っておくこと。

実行： python3 -m src.features.select_features [project ...]
project を指定しなければ pretrained_encoders の PROJECTS（6 件）。選び直しはリポジトリごとだが、
結果の selected.csv などは 1 回の実行でまとめて書くので、どれかの表がなければ何もせずに止める。
"""
import argparse
import logging
import sys

from src.features import table_constants as C
from src.features.feature_set import MODEL_FEATURES_BY_PROJECT
from src.features.selection import run
from src.common.settings import PROJECTS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="特徴量の表を読んで、リポジトリごとに特徴量を選び直す")
    ap.add_argument("projects", nargs="*", help="対象（既定は PROJECTS の 6 件）")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    projects = args.projects or list(PROJECTS)
    missing = [f"{p} の {period}" for p in projects for period in C.PERIODS
               if not (C.TABLE_ROOT / p / f"{period}.npz").exists()]
    if missing:
        print(f"表がありません：{', '.join(missing)}（先に python3 -m src.features.build_table）")
        return 1
    kept = run(projects)
    for p, names in kept.items():
        now = MODEL_FEATURES_BY_PROJECT.get(p)
        same = "今の一覧と同じ" if now is not None and list(now) == list(names) else (
            f"今の一覧と違う：増えた {sorted(set(names) - set(now or []))}・減った {sorted(set(now or []) - set(names))}"
            "（事前学習の前に feature_set.py を直す）")
        print(f"{p}: {len(names)} 個（{same}）")
    print(f"結果：{C.SELECTION_ROOT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
