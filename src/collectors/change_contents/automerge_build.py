"""Auto Merge 側のファイルの組み立てと、木の作り方（design.md §9.4・§9.5）。外部へのアクセスはない。

- 1 ファイルの A 側（Auto Merge 側）は、Get Diff の content を前から読んで組み立てる：ab と a の行を並べ、b は飛ばす。
  skip: n（両側に共通で省かれた n 行）は、今の版の同じ位置の n 行を手元の版の中身から写す。
- 行の終わりは答えに入っていないので \\n でつなぐ（最後の改行は、Gerrit が末尾の空の行で表している）。文字の符号化
  （UTF-8 か ISO-8859-1 か）は、収集済みの JSON の大きさ（size − size_delta）に合う方を選ぶ。どちらも合わなければ「合わない」として記録する。
  （2026-12-08 改めた：~~最後の改行の有無も大きさで選ぶ~~）
- 版ごとに、今の版の木から始めて一覧のファイルだけを Auto Merge 側に置き換えた木を作り、
  automerge_<repo>.git に refs/automerge/<下 2 桁>/<Change>/<版> で置く。収集した版のリポジトリ（<repo>.git）には書き込まない。
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import subprocess
import tempfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

from src.collectors.change_contents import config as C
from src.collectors.change_contents.automerge_targets import AMFile

logger = logging.getLogger(__name__)

ZERO_SHA = "0" * 40
GITLINK = "x-git/gitlink"
SYMLINK = "x-git/symlink"
# Gerrit は文字の符号化を UTF-8 で読み、読めなければ ISO-8859-1 で読む（JGit の RawParseUtils.decode）ので、両方を試す
ENCODINGS = ("utf-8", "latin-1")


# ---------------------------------------------------------------- 1 ファイルの組み立て

class SkipOutOfRange(ValueError):
    """skip の行が今の版の中身に足りない"""


def a_side_lines(content: Sequence[Dict], b_lines: Optional[List[bytes]]) -> List[object]:
    """content から A 側の行を並べる。行は str（Gerrit の答え）か bytes（skip で今の版から写した行）"""
    out: List[object] = []
    b_pos = 0
    for block in content or []:
        if "ab" in block:
            out.extend(block["ab"])
            b_pos += len(block["ab"])
        if "a" in block:
            out.extend(block["a"])
        if "b" in block:
            b_pos += len(block["b"])
        if "skip" in block:
            n = int(block["skip"])
            if b_lines is None or b_pos + n > len(b_lines):
                raise SkipOutOfRange(f"skip {n} 行が今の版の中身に足りない（位置 {b_pos}・今の版 "
                                     f"{0 if b_lines is None else len(b_lines)} 行）")
            out.extend(b_lines[b_pos:b_pos + n])
            b_pos += n
    return out


def split_lines(data: bytes) -> List[bytes]:
    """今の版の中身を行に分ける。Gerrit の行の並びにそろえ、最後の改行の後の空の行も 1 行と数える
    （2026-12-08 改めた：~~最後の改行の後の空は数えない~~。ファイルの末尾にかかる skip で 1 行足りなくならないように）"""
    if not data:
        return []
    return data.split(b"\n")


def candidates(lines: List[object]) -> List[Tuple[str, bytes]]:
    """A 側の中身の候補（符号化ごと）。
    Gerrit の行の並びは、最後の改行を末尾の空の要素で表す（2026-12-08 の試しで 152 ファイル中 150 が末尾 ''、
    meta_a.lines もそれを数える）ので、\\n でつなぐだけで元の中身になる。~~最後の改行の有無も候補にしていた~~
    （2026-12-08 改めた：余分な候補が、符号化の違いと同じバイト数になって「決められない」を生んだため）"""
    out: List[Tuple[str, bytes]] = []
    for enc in ENCODINGS:
        try:
            parts = [x if isinstance(x, bytes) else str(x).encode(enc) for x in lines]
        except UnicodeEncodeError:
            continue
        out.append((enc, b"\n".join(parts)))
    return out


@dataclass
class FileResult:
    ok: bool
    reason: str = ""
    data: bytes = b""
    mode: str = ""
    gitlink_sha: str = ""
    how: str = ""          # どの候補が合ったか（記録用）


def assemble(f: AMFile, diff: Dict, b_data: Optional[bytes]) -> FileResult:
    """1 ファイルの Auto Merge 側を組み立て、確かめる（§9.4・§9.5）。
    b_data は今の版の中身（skip を写すときに使う。無ければ None）"""
    meta_a = diff.get("meta_a") or {}
    # 名前：名前の変更なら元のパス、そうでなければ同じパス
    want_name = f.old_path if (f.status == "R" and f.old_path) else f.path
    if not meta_a:
        return FileResult(False, "Auto Merge 側が無い（meta_a が無い）")
    if meta_a.get("name") != want_name:
        return FileResult(False, f"名前が違う（Gerrit {meta_a.get('name')}・JSON {want_name}）")
    ctype = meta_a.get("content_type", "")
    try:
        lines = a_side_lines(diff.get("content") or [], split_lines(b_data) if b_data is not None else None)
    except SkipOutOfRange as e:
        return FileResult(False, str(e))
    if "lines" in meta_a and int(meta_a["lines"]) != len(lines):
        return FileResult(False, f"行数が違う（Gerrit {meta_a['lines']}・組み立て {len(lines)}）")
    mode = format(f.old_mode, "o") if f.old_mode else ""
    if ctype == GITLINK:
        text = " ".join(str(x if isinstance(x, str) else x.decode("utf-8", "replace")) for x in lines).strip()
        sha = text.split()[-1] if text.startswith("Subproject commit") else ""
        if len(sha) != 40:
            return FileResult(False, f"サブモジュールの中身が読めない（{text[:80]}）")
        return FileResult(True, data=b"", mode="160000", gitlink_sha=sha, how="gitlink")
    if ctype == SYMLINK:
        mode = "120000"
    # 候補は符号化の 2 つだけ。ASCII でない文字があれば UTF-8 の方が必ず長いので、大きさで 1 つに決まる
    # （~~2 通り残ったら両側に共通の行を今の版と比べて決める~~：2026-12-08 改めた。改行の候補をやめたので起きない）
    cands = candidates(lines)
    for how, data in cands:
        if len(data) == f.am_size:
            return FileResult(True, data=data, mode=mode or "100644", how=how)
    sizes = sorted({len(d) for _, d in cands})
    return FileResult(False, f"大きさが違う（JSON {f.am_size}・組み立て {sizes}）")


# ---------------------------------------------------------------- 答えの保存（jsonl.gz）

class RawStore:
    """Gerrit の答えをそのまま 1 行 1 ファイルで残す。AM_RAW_FLUSH_EVERY 件ごとに閉じて書き切る"""

    def __init__(self, path: Path, flush_every: int = C.AM_RAW_FLUSH_EVERY):
        self.path = Path(path)
        self.flush_every = flush_every
        self._fh = None
        self._n = 0

    def append(self, f: AMFile, diff: Dict) -> None:
        if self._fh is None:
            self._fh = gzip.open(self.path, "at", encoding="utf-8")
        rec = {"change": f.change, "ps": f.ps, "sha": f.sha, "path": f.path, "diff": diff}
        self._fh.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        self._n += 1
        if self._n % self.flush_every == 0:
            self.close()

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def iter_records(self) -> Iterator[Dict]:
        """読める行だけを返す（途中で落ちて末尾が壊れていても、そこまでは読む）"""
        if not self.path.exists():
            return
        try:
            with gzip.open(self.path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.endswith("\n"):
                        break
                    try:
                        yield json.loads(line)
                    except ValueError:
                        continue
        except (EOFError, OSError, zlib.error) as e:
            logger.warning(f"{self.path.name} の末尾が壊れている（{type(e).__name__}）。そこまでを使う")

    def repair(self) -> int:
        """末尾が壊れていたら、読める行だけで書き直す（追記の前に呼ぶ）。返り値は残した行の数"""
        if not self.path.exists():
            return 0
        broken = False
        n = 0
        try:
            with gzip.open(self.path, "rt", encoding="utf-8") as fh:
                for line in fh:
                    if not line.endswith("\n"):
                        broken = True
                        break
                    n += 1
        except (EOFError, OSError, zlib.error):
            broken = True
        if not broken:
            return n
        tmp = Path(str(self.path) + ".tmp")
        kept = 0
        with gzip.open(tmp, "wt", encoding="utf-8") as out:
            for rec in self.iter_records():
                out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                kept += 1
        os.replace(tmp, self.path)
        logger.warning(f"{self.path.name} の壊れた末尾を除いて書き直した（{kept} 行）")
        return kept

    def keys(self) -> set:
        return {(int(r["change"]), int(r["ps"]), r["path"]) for r in self.iter_records()}


# ---------------------------------------------------------------- git（Auto Merge 側のリポジトリ）

def _git(git_dir: Path, args: Sequence[str], data: Optional[bytes] = None,
         env_extra: Optional[Dict[str, str]] = None) -> bytes:
    env = dict(os.environ)
    env.update({"LC_ALL": "C", "LANG": "C", "GIT_TERMINAL_PROMPT": "0"})
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(["git", "--git-dir", str(git_dir)] + list(args), input=data, capture_output=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args[:2])} に失敗（{p.returncode}）: "
                           f"{p.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    return p.stdout


def init_am_repo(am_dir: Path, src_dir: Path) -> None:
    """automerge_<repo>.git を作り、<repo>.git の objects を代わりの置き場（相対パス）にする"""
    am_dir = Path(am_dir)
    if not (am_dir / "objects").exists():
        subprocess.run(["git", "init", "--bare", "-q", str(am_dir)], check=True, capture_output=True)
        _git(am_dir, ["config", "gc.auto", "0"])
    alt = am_dir / "objects" / "info" / "alternates"
    rel = os.path.relpath(Path(src_dir) / "objects", am_dir / "objects")
    if not alt.exists() or alt.read_text().strip() != rel:
        alt.parent.mkdir(parents=True, exist_ok=True)
        alt.write_text(rel + "\n")


def read_blob(am_dir: Path, sha: str, path: str) -> Optional[bytes]:
    """今の版の中身（無ければ None）"""
    try:
        return _git(am_dir, ["cat-file", "blob", f"{sha}:{path}"])
    except RuntimeError:
        return None


def list_refs(am_dir: Path) -> Dict[str, str]:
    out = _git(am_dir, ["for-each-ref", "--format=%(objectname) %(refname)", C.AM_REF_PREFIX + "/"]).decode()
    refs = {}
    for line in out.splitlines():
        sha, _, ref = line.partition(" ")
        if ref:
            refs[ref] = sha
    return refs


def delete_ref(am_dir: Path, ref: str) -> None:
    try:
        _git(am_dir, ["update-ref", "-d", ref])
    except RuntimeError:
        pass


@dataclass
class VersionBuild:
    ok: bool
    ref: str = ""
    commit: str = ""
    file_problems: List[Tuple[str, str]] = field(default_factory=list)   # (パス, 理由)
    error: str = ""


def index_records(files: List[AMFile], results: Dict[str, FileResult], blob_shas: Dict[str, str]) -> bytes:
    """update-index -z --index-info に渡す行（§9.4 の置き換えの表）"""
    recs: List[str] = []

    def put(mode: str, sha: str, path: str) -> None:
        recs.append(f"{mode} {sha}\t{path}\0")

    def remove(path: str) -> None:
        put("0", ZERO_SHA, path)

    for f in files:
        if not f.path or f.binary:
            continue                                   # ファイルが無い版・バイナリは何もしない
        if f.status in ("A", "C"):
            remove(f.path)
            continue
        r = results[f.path]
        sha = r.gitlink_sha or blob_shas[f.path]
        if f.status == "R":
            remove(f.path)
            put(r.mode, sha, f.old_path)
        else:                                          # 変更（M・W）と削除（D）
            put(r.mode, sha, f.path)
    return "".join(recs).encode("utf-8", "surrogateescape")


def build_version(am_dir: Path, files: List[AMFile], diffs: Dict[str, Dict]) -> VersionBuild:
    """1 つの版の Auto Merge の木を作って ref を置く。diffs はパス → Gerrit の答え（取ったファイルだけ）"""
    f0 = files[0]
    ref = C.am_ref(f0.change, f0.ps)
    results: Dict[str, FileResult] = {}
    problems: List[Tuple[str, str]] = []
    for f in files:
        if not f.path or not f.fetch:
            continue
        diff = diffs.get(f.path)
        if diff is None:
            problems.append((f.path, "答えが無い"))
            continue
        need_b = any("skip" in b for b in (diff.get("content") or []))
        b_data = read_blob(am_dir, f.sha, f.path) if need_b else None
        r = assemble(f, diff, b_data)
        if not r.ok:
            problems.append((f.path, r.reason))
        results[f.path] = r
    if problems:
        delete_ref(am_dir, ref)
        return VersionBuild(False, ref, file_problems=problems)
    try:
        blob_shas: Dict[str, str] = {}
        for path, r in results.items():
            if not r.gitlink_sha:
                blob_shas[path] = _git(am_dir, ["hash-object", "-w", "--stdin"], r.data).decode().strip()
        with tempfile.TemporaryDirectory() as td:
            env = {"GIT_INDEX_FILE": str(Path(td) / "index")}
            _git(am_dir, ["read-tree", f"{f0.sha}^{{tree}}"], env_extra=env)
            recs = index_records(files, results, blob_shas)
            if recs:
                _git(am_dir, ["update-index", "-z", "--index-info"], recs, env_extra=env)
            tree = _git(am_dir, ["write-tree"], env_extra=env).decode().strip()
        name, mail = C.AM_COMMIT_IDENT
        ident = {"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": mail, "GIT_AUTHOR_DATE": C.AM_COMMIT_DATE,
                 "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": mail, "GIT_COMMITTER_DATE": C.AM_COMMIT_DATE}
        msg = f"Auto Merge of change {f0.change} patch set {f0.ps} ({f0.sha})\n".encode()
        commit = _git(am_dir, ["commit-tree", tree], msg, env_extra=ident).decode().strip()
        _git(am_dir, ["update-ref", ref, commit])
        return VersionBuild(True, ref, commit)
    except RuntimeError as e:
        delete_ref(am_dir, ref)
        return VersionBuild(False, ref, error=str(e)[-300:])
