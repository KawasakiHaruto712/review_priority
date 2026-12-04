"""収集済みの JSON から取る版の一覧を作る（design.md §2.2）

版ごとに 1 行：（リポジトリ、Change の番号、版の番号、ref、コミットの SHA、1 番目の親の SHA、版の作成日時）。
- 親の SHA は JSON の commit.parents[0].commit。無ければ空（§4 の確かめで扱う）。
- ref が版の ref の形でない行は ref_ok=0 にして残す（取らずに記録する）。
外部へのアクセスはない。
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable, List, Tuple

logger = logging.getLogger(__name__)

# 版の ref の形：refs/changes/<下 2 桁>/<Change の番号>/<版の番号>
REF_RX = re.compile(r"^refs/changes/(\d{2})/(\d+)/(\d+)$")


@dataclass
class Target:
    repo: str
    change: int
    ps: int
    ref: str
    sha: str
    parent: str
    created: str
    ref_ok: int   # 1 = 版の ref の形、0 = 形でない（取らずに記録する）


TARGET_FIELDS = [f.name for f in fields(Target)]


def ref_is_valid(ref: str, change: int, ps: int) -> bool:
    """ref が版の ref の形で、Change の番号・版の番号・下 2 桁が合っているか"""
    m = REF_RX.match(ref or "")
    if not m:
        return False
    return (int(m.group(2)) == change and int(m.group(3)) == ps
            and m.group(1) == f"{change % 100:02d}")


def targets_from_change(repo: str, change: dict) -> List[Target]:
    """1 つの Change の JSON から、版ごとの行を作る"""
    number = int(change["_number"])
    rows = []
    for sha, rev in (change.get("revisions") or {}).items():
        ps = rev.get("_number")
        ps = int(ps) if ps is not None else -1
        ref = rev.get("ref") or ""
        parents = ((rev.get("commit") or {}).get("parents") or [])
        parent = (parents[0] or {}).get("commit", "") if parents else ""
        rows.append(Target(repo=repo, change=number, ps=ps, ref=ref, sha=sha, parent=parent or "",
                           created=rev.get("created", "") or "",
                           ref_ok=int(ref_is_valid(ref, number, ps))))
    return rows


def _read_files(args: Tuple[str, List[str]]) -> Tuple[List[Target], List[Tuple[str, str]]]:
    repo, paths = args
    rows: List[Target] = []
    bad: List[Tuple[str, str]] = []
    for p in paths:
        try:
            with open(p, encoding="utf-8") as fh:
                rows.extend(targets_from_change(repo, json.load(fh)))
        except Exception as e:  # 読めないファイルは止めずに記録する
            bad.append((os.path.basename(p), f"{type(e).__name__}: {str(e)[:200]}"))
    return rows, bad


def change_files(src: Path, repo: str) -> List[str]:
    d = Path(src) / repo / "changes"
    return sorted(str(d / n) for n in os.listdir(d) if n.startswith("change_") and n.endswith(".json"))


def build_targets(src: Path, repo: str, workers: int = 4,
                  chunk: int = 2000) -> Tuple[List[Target], List[Tuple[str, str]]]:
    """リポジトリの全 JSON を読み、版の一覧と読めなかったファイルを返す（Change の番号・版の番号の順）"""
    files = change_files(src, repo)
    jobs = [(repo, files[i:i + chunk]) for i in range(0, len(files), chunk)]
    rows: List[Target] = []
    bad: List[Tuple[str, str]] = []
    if workers <= 1 or len(jobs) <= 1:
        results: Iterable = map(_read_files, jobs)
    else:
        ex = ProcessPoolExecutor(max_workers=workers)
        results = ex.map(_read_files, jobs)
    for r, b in results:
        rows.extend(r)
        bad.extend(b)
    if workers > 1 and len(jobs) > 1:
        ex.shutdown()
    rows.sort(key=lambda t: (t.change, t.ps))
    logger.info(f"[{repo}] JSON {len(files)} 件から版 {len(rows)} 本"
                f"（ref の形でない {sum(1 for t in rows if not t.ref_ok)}・読めないファイル {len(bad)}）")
    return rows, bad


def write_targets(path: Path, rows: List[Target]) -> None:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TARGET_FIELDS)
        w.writeheader()
        for t in rows:
            w.writerow(asdict(t))
    os.replace(tmp, path)


def read_targets(path: Path) -> List[Target]:
    with open(path, encoding="utf-8", newline="") as fh:
        return [Target(repo=r["repo"], change=int(r["change"]), ps=int(r["ps"]), ref=r["ref"], sha=r["sha"],
                       parent=r["parent"], created=r["created"], ref_ok=int(r["ref_ok"]))
                for r in csv.DictReader(fh)]


def load_or_build(src: Path, out: Path, repo: str, rebuild: bool = True,
                  workers: int = 4) -> Tuple[List[Target], List[Tuple[str, str]]]:
    """targets_<repo>.csv を作り直す（rebuild=False で既にあればそれを読む）"""
    path = Path(out) / f"targets_{repo}.csv"
    if not rebuild and path.exists():
        return read_targets(path), []
    rows, bad = build_targets(src, repo, workers=workers)
    write_targets(path, rows)
    return rows, bad
