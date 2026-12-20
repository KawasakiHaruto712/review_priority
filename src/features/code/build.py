"""全部の版の 12 個を計算して表に書く（design.md §13.9）。

- 版の一覧は版の中身の収集の表（`<中身>/targets_<repo>.csv`。収集済みの JSON の全部の版）。標本はとらない。
- 変更前（§13.9.2・決まり⑦）：親が 1 つならその親、2 つなら Auto Merge（`automerge_<repo>.git` の
  `refs/automerge/<下 2 桁>/<Change>/<版>`）、3 つ以上なら 1 番目の親、無ければ空の木。親は git のコミットから読む。
- 中身の取れない版（§13.9.4 の最後）は値を入れず、状態を unavailable・理由つきで残す：
  版のコミットが手元に無い（Gerrit に無い・SHA が違う）／変更前のコミットが無い／Auto Merge の ref が無い（取れていない・照合で合わない）。
- Change の番号の下 2 桁で 100 に分け、1 つずつ書き終えてから次へ（書き終えた分は、もう一度動かしても飛ばす）。
- 1 つの版で思いがけない失敗が起きても止めず、状態 error・理由つきで残し、最後に数を出す（黙って抜かさない）。
"""
from __future__ import annotations

import csv
import gzip
import json
import logging
import os
import platform
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from src.analysis.preliminary_analysis.pretrained_encoders.features.code import constants as C
from src.analysis.preliminary_analysis.pretrained_encoders.features.code import gitdiff, lizard_metrics
from src.analysis.preliminary_analysis.pretrained_encoders.features.code.version_features import compute
from src.collectors.change_contents.config import am_git_dir_name, am_ref, git_dir_name

logger = logging.getLogger(__name__)

STATUS_ERROR = "error"
_REPO_ROOT = Path(__file__).resolve().parents[6]


@dataclass(frozen=True)
class Version:
    change: int
    ps: int
    sha: str


# ── git の中身を読む ─────────────────────────────────────
class GitObjects:
    """`git cat-file --batch` を 1 本立てたまま、中身を読む。"""

    def __init__(self, git_dir: Path):
        self.git_dir = git_dir
        self.proc = subprocess.Popen(["git", "--git-dir", str(git_dir), "cat-file", "--batch"],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=gitdiff.git_env())

    def read(self, sha: str) -> tuple[str, bytes] | None:
        """(種類, 中身)。無ければ None。"""
        self.proc.stdin.write(sha.encode("ascii") + b"\n")
        self.proc.stdin.flush()
        header = self.proc.stdout.readline()
        if not header:
            raise RuntimeError(f"git cat-file が止まりました（{self.git_dir}）")
        parts = header.split()
        if len(parts) == 2 and parts[1] == b"missing":
            return None
        if len(parts) != 3:
            raise RuntimeError(f"git cat-file の答えが読めません：{header[:100]!r}")
        size = int(parts[2])
        data = self.proc.stdout.read(size)
        self.proc.stdout.read(1)                     # 中身の後ろの改行
        return parts[1].decode("ascii"), data

    def read_blob(self, sha: str) -> bytes:
        got = self.read(sha)
        if got is None or got[0] != "blob":
            raise RuntimeError(f"ファイルの中身 {sha} がありません（{self.git_dir}）")
        return got[1]

    def parents(self, sha: str) -> list[str] | None:
        """コミットの親の並び。コミットが無ければ None。"""
        got = self.read(sha)
        if got is None or got[0] != "commit":
            return None
        out = []
        for line in got[1].split(b"\n"):
            if not line:
                break                               # 見出しの終わり
            if line.startswith(b"parent "):
                out.append(line[7:].decode("ascii"))
        return out

    def exists(self, sha: str) -> bool:
        return self.read(sha) is not None

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait()


def automerge_refs(am_dir: Path) -> dict[str, str]:
    """Auto Merge の ref の一覧（名前 → コミット）。リポジトリが無ければ空。"""
    if not am_dir.exists():
        return {}
    res = subprocess.run(["git", "--git-dir", str(am_dir), "for-each-ref", "--format=%(objectname) %(refname)",
                          "refs/automerge/"], capture_output=True, text=True, env=gitdiff.git_env(), check=True)
    out = {}
    for line in res.stdout.splitlines():
        sha, ref = line.split(" ", 1)
        out[ref] = sha
    return out


# ── 1 つの版 ───────────────────────────────────────────
def _row(v: Version, status: str, reason: str = "", before: str = "", values=None, stats=None) -> dict:
    row = {"change": v.change, "ps": v.ps, "sha": v.sha, "status": status, "reason": reason, "before": before}
    for k in C.CODE_FEATURES:
        row[k] = "" if values is None else values[k]
    for k in C.STAT_COLUMNS:
        row[k] = "" if stats is None else stats[k]
    return row


class RepoReader:
    """1 つのリポジトリの版を計算する（1 つのプロセスの中で使う）。"""

    def __init__(self, repo: str, contents_dir: Path, am_refs: dict[str, str]):
        self.src_dir = Path(contents_dir) / git_dir_name(repo)
        self.am_dir = Path(contents_dir) / am_git_dir_name(repo)
        if not self.src_dir.exists():
            raise FileNotFoundError(f"版の中身のリポジトリがありません：{self.src_dir}")
        self.am_refs = am_refs
        self.src = GitObjects(self.src_dir)
        self.am: GitObjects | None = None
        self.cache = lizard_metrics.MetricsCache()

    def _am_objects(self) -> GitObjects:
        if self.am is None:
            self.am = GitObjects(self.am_dir)       # Auto Merge 側の中身と、版の中身（代わりの置き場として）の両方を読める
        return self.am

    def version(self, v: Version) -> dict:
        parents = self.src.parents(v.sha)
        if parents is None:
            return _row(v, C.STATUS_UNAVAILABLE, C.REASON_NO_COMMIT)
        git_dir, objects = self.src_dir, self.src
        if not parents:
            kind, before = C.BEFORE_EMPTY, C.EMPTY_TREE
        elif len(parents) == 2:
            before = self.am_refs.get(am_ref(v.change, v.ps))
            if before is None:
                return _row(v, C.STATUS_UNAVAILABLE, C.REASON_NO_AUTOMERGE, C.BEFORE_AUTOMERGE)
            kind, git_dir, objects = C.BEFORE_AUTOMERGE, self.am_dir, self._am_objects()
        else:
            kind = C.BEFORE_PARENT if len(parents) == 1 else C.BEFORE_FIRST_PARENT
            before = parents[0]
            if not self.src.exists(before):
                return _row(v, C.STATUS_UNAVAILABLE, C.REASON_NO_PARENT, kind)
        pairs = gitdiff.parse(gitdiff.run_diff_tree(git_dir, before, v.sha))

        def metrics_of(sha: str, path: str, mode: str):
            if mode not in C.REGULAR_MODES:
                return None                          # シンボリックリンク・サブモジュールは Lizard に渡さない
            return self.cache.get(sha, path, objects.read_blob)

        res = compute(pairs, metrics_of)
        return _row(v, C.STATUS_OK, "", kind, res.values, res.stats)

    def close(self) -> None:
        self.src.close()
        if self.am is not None:
            self.am.close()


# ── 分けた 1 つ（下 2 桁） ────────────────────────────────
def shard_path(out_dir: Path, shard: int) -> Path:
    return Path(out_dir) / "shards" / f"{shard:02d}.csv.gz"


def run_shard(repo: str, contents_dir: str, out_dir: str, shard: int, versions: list[tuple[int, int, str]],
              am_refs: dict[str, str]) -> dict:
    """1 つ分を計算して書く（別のプロセスで動く）。数を返す。"""
    lizard_metrics.check_version()
    t0 = time.perf_counter()
    reader = RepoReader(repo, Path(contents_dir), am_refs)
    rows = []
    try:
        for change, ps, sha in sorted(versions):
            v = Version(change, ps, sha)
            try:
                rows.append(reader.version(v))
            except Exception as e:      # 止めずに残す
                rows.append(_row(v, STATUS_ERROR, f"{type(e).__name__}: {str(e)[:300]}"))
    finally:
        reader.close()
    path = shard_path(Path(out_dir), shard)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=C.TABLE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)
    counts = Counter(r["status"] for r in rows)
    return {"shard": shard, "rows": len(rows), "counts": dict(counts), "sec": round(time.perf_counter() - t0, 1),
            "cache_hits": reader.cache.hits, "cache_misses": reader.cache.misses, "isolated_files": reader.cache.isolated}


def read_shard(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ── 1 つのリポジトリ ───────────────────────────────────
def read_targets(contents_dir: Path, repo: str) -> list[tuple[int, int, str]]:
    path = Path(contents_dir) / f"targets_{repo}.csv"
    with open(path, encoding="utf-8", newline="") as fh:
        return [(int(r["change"]), int(r["ps"]), r["sha"]) for r in csv.DictReader(fh)]


def _shard_needs_redo(path: Path) -> bool:
    return any(r["status"] != C.STATUS_OK for r in read_shard(path))


def _rel(path: Path) -> str:
    """記録に書く場所：リポジトリの中なら相対パス、外なら最後の名前だけ（機械の場所を残さない）。"""
    p = Path(path).resolve()
    try:
        return str(p.relative_to(_REPO_ROOT))
    except ValueError:
        return p.name


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], cwd=_REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_repo(repo: str, contents_dir: Path = C.CONTENTS_DIR, out_root: Path = C.OUTPUT_ROOT, workers: int = 1,
               shards: list[int] | None = None, redo_unavailable: bool = False) -> dict:
    """1 つのリポジトリを計算し、summary.json を書いて返す。"""
    lizard_metrics.check_version()
    contents_dir, out_dir = Path(contents_dir), Path(out_root) / repo
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / ".lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError(f"{lock} があります。別のプロセスが計算しているか、前の実行が途中で落ちました。"
                           f"動いていないことを確かめてから消してください")
    with os.fdopen(fd, "w") as fh:
        fh.write(f"pid={os.getpid()} started={datetime.now(timezone.utc).isoformat()}\n")
    t0 = time.perf_counter()
    try:
        targets = read_targets(contents_dir, repo)
        by_shard: dict[int, list] = {s: [] for s in range(C.SHARDS)}   # 版の無い分も空の表を書く（読む側が 100 分そろっているかで確かめるため）
        for change, ps, sha in targets:
            by_shard.setdefault(change % C.SHARDS, []).append((change, ps, sha))
        wanted = sorted(by_shard) if shards is None else [s for s in sorted(set(shards)) if s in by_shard]
        todo = []
        for s in wanted:
            p = shard_path(out_dir, s)
            if p.exists() and not (redo_unavailable and _shard_needs_redo(p)):
                continue
            todo.append(s)
        am_refs = automerge_refs(contents_dir / am_git_dir_name(repo))
        logger.info(f"[{repo}] 版 {len(targets)}・分けた数 {len(by_shard)}・今回計算する {len(todo)}・"
                    f"Auto Merge の ref {len(am_refs)}")
        isolated = 0
        if todo:
            with ProcessPoolExecutor(max_workers=max(1, workers)) as ex:
                futs = {ex.submit(run_shard, repo, str(contents_dir), str(out_dir), s, by_shard[s], am_refs): s
                        for s in todo}
                for k, fut in enumerate(as_completed(futs), 1):
                    s = futs[fut]
                    try:
                        r = fut.result()
                        isolated += r["isolated_files"]
                        logger.info(f"[{repo}] {k}/{len(todo)} 下 2 桁 {s:02d}：{r['rows']} 版 {r['counts']}・{r['sec']} 秒・"
                                    f"別プロセスで読んだファイル {r['isolated_files']}")
                    except Exception:
                        logger.exception(f"[{repo}] 下 2 桁 {s:02d} が失敗しました（書いていません。もう一度動かせば計算します）")
        summary = summarize(repo, out_dir, targets, by_shard)
        summary.update({"elapsed_sec_this_run": round(time.perf_counter() - t0, 1), "contents_dir": _rel(contents_dir),
                        "isolate_bytes": C.ISOLATE_BYTES, "isolated_files_this_run": isolated})
        with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=2)
        return summary
    finally:
        lock.unlink(missing_ok=True)


def summarize(repo: str, out_dir: Path, targets: list, by_shard: dict) -> dict:
    """書き終えた分を全部読み、数を出す。全部そろっていれば、版の一覧と 1 対 1 かも確かめる。"""
    done = [s for s in sorted(by_shard) if shard_path(out_dir, s).exists()]
    status, reasons, before = Counter(), Counter(), Counter()
    recursion_versions = recursion_files = dup_files = 0
    seen = set()
    for s in done:
        for r in read_shard(shard_path(out_dir, s)):
            seen.add((int(r["change"]), int(r["ps"])))
            status[r["status"]] += 1
            if r["status"] != C.STATUS_OK:
                reasons[f"{r['status']}: {r['reason'] if r['status'] != STATUS_ERROR else r['reason'].split(':', 1)[0]}"] += 1
                continue
            before[r["before"]] += 1
            rf = int(r["recursion_files"])
            recursion_files += rf
            recursion_versions += rf > 0
            dup_files += int(r["duplicate_method_files"])
    complete = len(done) == len(by_shard)
    target_keys = {(c, p) for c, p, _s in targets}
    return {
        "repo": repo, "created_at": datetime.now(timezone.utc).isoformat(),
        "versions": len(targets), "shards_done": len(done), "shards_total": len(by_shard), "complete": complete,
        "rows": sum(status.values()), "status": dict(status), "not_ok_reasons": dict(reasons), "before": dict(before),
        "recursion_files": recursion_files, "versions_with_recursion": recursion_versions,
        "duplicate_method_files": dup_files,
        "matches_targets": (seen == target_keys) if complete else None,
        "lizard": C.LIZARD_VERSION, "git": _git("--version"), "python": platform.python_version(),
        "code_commit": _git("rev-parse", "HEAD"), "uncommitted_changes": bool(_git("status", "--porcelain")),
    }
