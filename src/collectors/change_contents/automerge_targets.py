"""マージの版の、Auto Merge 側を取るファイルの表（design.md §9.2）

収集済みの JSON の、親が 2 つの版の files（'/' で始まる Gerrit の特別なファイルを除く）を 1 行 1 ファイルにする。
取らないもの（fetch=0）：状態が追加（A）・コピー（C）・バイナリ。ファイルが 1 つもない版は、ファイルの行の代わりに
path が空の行を 1 つ置く（Auto Merge の木＝今の版の木。§9.4 で ref だけ作る）。
親が 3 つ以上の版は表に入れない（Gerrit どおり 1 番目の親と比べる。1 番目の親は手元にある）。
外部へのアクセスはない。
"""

from __future__ import annotations

import csv
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from src.collectors.change_contents.targets import change_files

logger = logging.getLogger(__name__)


@dataclass
class AMFile:
    repo: str
    change: int
    ps: int
    sha: str          # 版のコミットの SHA
    path: str         # 今の版のパス（JSON の files のキー）。ファイルが 1 つもない版は空
    old_path: str     # 名前の変更・コピーの元のパス（JSON の old_path）。無ければ空
    status: str       # JSON の status（無ければ M＝変更）
    old_mode: int     # JSON の old_mode（Auto Merge 側のモード。無ければ 0）
    binary: int
    am_size: int      # Auto Merge 側のバイト数（JSON の size − size_delta）
    fetch: int        # 1 = Gerrit から取る

    @property
    def key(self) -> Tuple[int, int, str]:
        return (self.change, self.ps, self.path)


AMFILE_FIELDS = [f.name for f in fields(AMFile)]
NO_FETCH_STATUS = ("A", "C")


def files_from_change(repo: str, change: dict) -> Tuple[List[AMFile], int]:
    """1 つの Change の JSON から、親が 2 つの版の行を作る。2 つ目の値は親が 3 つ以上の版の数"""
    number = int(change["_number"])
    rows: List[AMFile] = []
    n3 = 0
    for sha, rev in (change.get("revisions") or {}).items():
        parents = ((rev.get("commit") or {}).get("parents") or [])
        if len(parents) < 2:
            continue
        if len(parents) > 2:
            n3 += 1
            continue
        ps = int(rev.get("_number", -1))
        files = {k: v for k, v in (rev.get("files") or {}).items() if not k.startswith("/")}
        if not files:
            rows.append(AMFile(repo, number, ps, sha, "", "", "", 0, 0, 0, 0))
            continue
        for path in sorted(files):
            v = files[path] or {}
            status = v.get("status") or "M"
            binary = int(bool(v.get("binary")))
            am_size = int(v.get("size", 0) or 0) - int(v.get("size_delta", 0) or 0)
            fetch = int(not binary and status not in NO_FETCH_STATUS)
            rows.append(AMFile(repo, number, ps, sha, path, v.get("old_path", "") or "", status,
                               int(v.get("old_mode", 0) or 0), binary, am_size, fetch))
    return rows, n3


def _read_files(args: Tuple[str, List[str]]) -> Tuple[List[AMFile], int, List[Tuple[str, str]]]:
    repo, paths = args
    rows: List[AMFile] = []
    n3 = 0
    bad: List[Tuple[str, str]] = []
    for p in paths:
        try:
            with open(p, encoding="utf-8") as fh:
                r, k = files_from_change(repo, json.load(fh))
            rows.extend(r)
            n3 += k
        except Exception as e:  # 読めないファイルは止めずに記録する
            bad.append((os.path.basename(p), f"{type(e).__name__}: {str(e)[:200]}"))
    return rows, n3, bad


def build(src: Path, repo: str, workers: int = 4, chunk: int = 2000
          ) -> Tuple[List[AMFile], int, List[Tuple[str, str]]]:
    """リポジトリの全 JSON を読み、表・親が 3 つ以上の版の数・読めなかったファイルを返す"""
    files = change_files(src, repo)
    jobs = [(repo, files[i:i + chunk]) for i in range(0, len(files), chunk)]
    rows: List[AMFile] = []
    n3 = 0
    bad: List[Tuple[str, str]] = []
    if workers <= 1 or len(jobs) <= 1:
        results: Iterable = map(_read_files, jobs)
        for r, k, b in results:
            rows.extend(r); n3 += k; bad.extend(b)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r, k, b in ex.map(_read_files, jobs):
                rows.extend(r); n3 += k; bad.extend(b)
    rows.sort(key=lambda f: (f.change, f.ps, f.path))
    return rows, n3, bad


def write(path: Path, rows: List[AMFile]) -> None:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=AMFILE_FIELDS)
        w.writeheader()
        for f in rows:
            w.writerow(asdict(f))
    os.replace(tmp, path)


def read(path: Path) -> List[AMFile]:
    with open(path, encoding="utf-8", newline="") as fh:
        return [AMFile(r["repo"], int(r["change"]), int(r["ps"]), r["sha"], r["path"], r["old_path"], r["status"],
                       int(r["old_mode"]), int(r["binary"]), int(r["am_size"]), int(r["fetch"]))
                for r in csv.DictReader(fh)]


def by_version(rows: List[AMFile]) -> Dict[Tuple[int, int], List[AMFile]]:
    """（Change の番号, 版の番号）→ その版の行（ファイルが 1 つもない版は path が空の 1 行）"""
    out: Dict[Tuple[int, int], List[AMFile]] = {}
    for f in rows:
        out.setdefault((f.change, f.ps), []).append(f)
    return out


def counts(rows: List[AMFile]) -> Dict[str, int]:
    v = by_version(rows)
    real = [f for f in rows if f.path]
    return {"versions": len(v),
            "versions_zero_files": sum(1 for fs in v.values() if not fs[0].path),
            "files": len(real),
            "files_to_fetch": sum(f.fetch for f in real),
            "files_added_or_copied": sum(1 for f in real if f.status in NO_FETCH_STATUS),
            "files_binary": sum(f.binary for f in real)}
