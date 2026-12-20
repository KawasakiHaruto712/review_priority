"""変更前の木と今の版の木の `git diff-tree` を流し、変えたファイルと塊を読む（design.md §13.9.2・決まり⑤）。

数え方は git の既定に任せる：前後 3 行の文脈・名前の変更を見つける（`-M`。似ている 50%）・空白は無視しない・
バイナリは `@@` が出ないので塊 0。git の設定（全体・利用者）は読まない（既定から変わらないように）。

出力は `--patch-with-raw -z`：先に変えたファイルの一覧（-z なので名前は区切り文字 NUL で、引用符で囲まれない）、
続いて同じ順でファイルごとの差分（`diff --git` で始まる。種類の変更 T だけは削除と追加の 2 つ）。差分の中の行は必ず ` `・`+`・`-`・`\\` のどれかで始まるので、
行頭の `diff --git ` と `@@ ` は見出しとして見分けられる。
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

_HUNK_RE = re.compile(rb"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_ZERO_SHA = "0" * 40


@dataclass
class FilePair:
    """変えたファイル 1 つ（git の 1 組）。削除なら new_*、追加なら old_* が空。"""
    status: str                 # git の状態の 1 文字目（A・D・M・R・T など）
    old_mode: str
    new_mode: str
    old_sha: str                # 無い側は空文字
    new_sha: str
    old_path: str
    new_path: str
    hunks_added_only: int = 0
    hunks_deleted_only: int = 0
    hunks_mixed: int = 0
    deleted_lines: list[int] = field(default_factory=list)   # 変更前のファイルの行番号（1 始まり）
    added_lines: list[int] = field(default_factory=list)     # 今の版のファイルの行番号

    @property
    def has_old(self) -> bool:
        return bool(self.old_sha)

    @property
    def has_new(self) -> bool:
        return bool(self.new_sha)


class DiffError(RuntimeError):
    """git diff-tree が失敗した、または出力が読めない。"""


def git_env() -> dict[str, str]:
    """git の全体・利用者の設定を読ませない環境変数。"""
    env = dict(os.environ)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env.pop("GIT_DIR", None)
    return env


def run_diff_tree(git_dir: Path, before: str, after: str, env: dict[str, str] | None = None) -> bytes:
    cmd = ["git", "--git-dir", str(git_dir), "diff-tree", "-r", "-M", "--patch-with-raw", "-z",
           "--no-ext-diff", "--no-textconv", before, after]
    res = subprocess.run(cmd, capture_output=True, env=env or git_env())
    if res.returncode != 0:
        raise DiffError(f"git diff-tree {before} {after} が失敗しました：{res.stderr.decode(errors='replace').strip()[-300:]}")
    return res.stdout


def _decode_path(b: bytes) -> str:
    return b.decode("utf-8", errors="surrogateescape")


def parse(out: bytes) -> list[FilePair]:
    """`--patch-with-raw -z` の出力を読む。"""
    pairs: list[FilePair] = []
    i, n = 0, len(out)
    while i < n and out[i:i + 1] == b":":
        j = out.index(b"\0", i)
        old_mode, new_mode, old_sha, new_sha, status = out[i + 1:j].decode("ascii").split(" ")
        i = j + 1
        j = out.index(b"\0", i)
        p1 = _decode_path(out[i:j])
        i = j + 1
        p2 = p1
        if status[:1] in ("R", "C"):
            j = out.index(b"\0", i)
            p2 = _decode_path(out[i:j])
            i = j + 1
        st = status[:1]
        has_old = st != "A" and old_sha != _ZERO_SHA
        has_new = st != "D" and new_sha != _ZERO_SHA
        pairs.append(FilePair(status=st, old_mode=old_mode, new_mode=new_mode,
                              old_sha=old_sha if has_old else "", new_sha=new_sha if has_new else "",
                              old_path=p1 if has_old else "", new_path=p2 if has_new else ""))
    patch = out[i:]
    if patch.startswith(b"\0"):
        patch = patch[1:]
    sections = _split_sections(patch)
    # 種類の変更（T）は、一覧では 1 行なのに、本文は「変更前の削除」と「今の追加」の 2 つに分かれて出る
    # （git は種類の違うもの同士の中身を比べない）。T の 1 行に本文の 2 つを組にする（design.md §13.9.7 n）
    expected = sum(2 if p.status == "T" else 1 for p in pairs)
    if len(sections) != expected:
        raise DiffError(f"差分の数（{len(sections)}）が変えたファイルの数から見込んだ数（{expected}。"
                        f"ファイル {len(pairs)}・うち種類の変更 {expected - len(pairs)}）と合いません")
    k = 0
    for pair in pairs:
        for _ in range(2 if pair.status == "T" else 1):
            _read_hunks(pair, sections[k])
            k += 1
    return pairs


def _split_sections(patch: bytes) -> list[list[bytes]]:
    sections: list[list[bytes]] = []
    for line in patch.split(b"\n"):
        if line.startswith(b"diff --git "):
            sections.append([])
        elif sections:
            sections[-1].append(line)
        elif line:
            raise DiffError("差分の最初が `diff --git` ではありません")
    return sections


def _read_hunks(pair: FilePair, lines: list[bytes]) -> None:
    old_ln = new_ln = 0
    in_hunk = has_add = has_del = False

    def close():
        if not in_hunk:
            return
        if has_add and has_del:
            pair.hunks_mixed += 1
        elif has_add:
            pair.hunks_added_only += 1
        elif has_del:
            pair.hunks_deleted_only += 1

    for line in lines:
        m = _HUNK_RE.match(line)
        if m:
            close()
            old_ln, new_ln = int(m.group(1)), int(m.group(2))
            in_hunk, has_add, has_del = True, False, False
            continue
        if not in_hunk or not line:
            continue                          # 見出しの行（--- / +++ / index など）と、出力の最後の空
        c = line[:1]
        if c == b" ":
            old_ln += 1
            new_ln += 1
        elif c == b"-":
            pair.deleted_lines.append(old_ln)
            old_ln += 1
            has_del = True
        elif c == b"+":
            pair.added_lines.append(new_ln)
            new_ln += 1
            has_add = True
        elif c == b"\\":
            continue                          # "\ No newline at end of file"
        else:
            raise DiffError(f"塊の中に読めない行があります：{line[:80]!r}")
    close()
