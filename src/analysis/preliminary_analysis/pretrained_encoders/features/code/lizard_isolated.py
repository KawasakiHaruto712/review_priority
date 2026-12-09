"""大きいファイルを、使い捨ての別プロセスで Lizard に読ませる（design.md §13.9.7 m）。

大きいファイル（2.9 MB の翻訳ファイルで 1 回 590 MB など）を読むときの一時的なメモリは、読み終えても
OS に返されずにプロセスに残り、版を読むたびに積み上がる。別プロセスで読み、読み終えたらそのプロセスを閉じれば、
メモリは確実に返る。読み方は `lizard_metrics.analyze` そのもの（同じ関数を子のプロセスで呼ぶ）なので、値は変わらない。

親から子へは (ファイル名, 中身) を、子から親へは結果を pickle で渡す（どちらも自分のプロセスどうし）。
子が落ちたら IsolatedLizardError を出す（呼ぶ側の版は error として残り、計算は止まらない）。
"""
from __future__ import annotations

import pickle
import subprocess
import sys
from pathlib import Path

from src.analysis.preliminary_analysis.pretrained_encoders.features.code.lizard_metrics import (
    FileMetrics, analyze, check_version)

_REPO_ROOT = Path(__file__).resolve().parents[6]
_MODULE = "src.analysis.preliminary_analysis.pretrained_encoders.features.code.lizard_isolated"


class IsolatedLizardError(RuntimeError):
    pass


def analyze_isolated(path: str, data: bytes) -> FileMetrics | None:
    """`analyze(path, data)` を別プロセスで行う。読めないファイルなら None。"""
    payload = pickle.dumps((path, data), protocol=pickle.HIGHEST_PROTOCOL)
    res = subprocess.run([sys.executable, "-m", _MODULE], input=payload, capture_output=True, cwd=_REPO_ROOT)
    if res.returncode != 0:
        err = res.stderr.decode(errors="replace").strip()[-300:]
        raise IsolatedLizardError(f"別プロセスの Lizard が終了コード {res.returncode} で終わりました（{len(data)} バイト）：{err}")
    try:
        out = pickle.loads(res.stdout)
    except Exception as e:
        raise IsolatedLizardError(f"別プロセスの Lizard の結果を読めません：{type(e).__name__}") from e
    if out is None:
        return None
    ccn, nd, methods, recursion = out
    return FileMetrics(ccn=ccn, nd=nd, methods=methods, recursion=recursion)


def _main() -> None:
    check_version()
    path, data = pickle.load(sys.stdin.buffer)
    m = analyze(path, data)
    out = None if m is None else (m.ccn, m.nd, m.methods, m.recursion)
    sys.stdout.buffer.write(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
    sys.stdout.buffer.flush()


if __name__ == "__main__":
    _main()
