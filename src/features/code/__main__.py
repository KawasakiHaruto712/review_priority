"""コードの情報から作る 12 個を、全部の版について計算して表に書く（design.md §13.9）。

実行：
  python3 -m src.analysis.preliminary_analysis.pretrained_encoders.features.code [repo ...] [--workers N]
  python3 -m src.analysis.preliminary_analysis.pretrained_encoders.features.code go --shards 0 1      # 試し：下 2 桁が 00・01 の Change だけ
  python3 -m src.analysis.preliminary_analysis.pretrained_encoders.features.code --redo-unavailable    # 取れなかった版のある分を計算し直す
repo を指定しなければ 6 件を順に回す。外部へのアクセスはしない（手元の版の中身を読むだけ）。
1 件で失敗しても止めずに次へ進み、失敗したものを最後にまとめて出す。
"""
import argparse
import logging
import sys
from pathlib import Path

from src.analysis.preliminary_analysis.pretrained_encoders.features.code import constants as C
from src.analysis.preliminary_analysis.pretrained_encoders.features.code.build import build_repo
from src.analysis.preliminary_analysis.pretrained_encoders.utils.constants import PROJECTS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="コードの情報から作る 12 個を版ごとに計算する")
    ap.add_argument("repos", nargs="*", help="対象（既定は PROJECTS の 6 件）")
    ap.add_argument("--contents", type=Path, default=C.CONTENTS_DIR, help="版の中身の置き場所（change_contents の出力先）")
    ap.add_argument("--out", type=Path, default=C.OUTPUT_ROOT, help="表の置き場所")
    ap.add_argument("--workers", type=int, default=1, help="並べるプロセスの数")
    ap.add_argument("--shards", type=int, nargs="+", default=None, help="Change の番号の下 2 桁で絞る（試し用）")
    ap.add_argument("--redo-unavailable", action="store_true",
                    help="取れなかった版・失敗した版のある分を計算し直す（Auto Merge を取り終えた後など）")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    failed, done = [], []
    for repo in args.repos or list(PROJECTS):
        try:
            s = build_repo(repo, args.contents, args.out, args.workers, args.shards, args.redo_unavailable)
            done.append(f"{repo}：{s['shards_done']}/{s['shards_total']} 分・{s['status']}"
                        + (f"・取れない／失敗 {s['not_ok_reasons']}" if s["not_ok_reasons"] else ""))
        except Exception as e:
            logging.exception(f"[{repo}] 失敗しました")
            failed.append((repo, repr(e)))
    for d in done:
        print(f"完了：{d}")
    if failed:
        print("失敗したもの：")
        for repo, e in failed:
            print(f"  {repo}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
