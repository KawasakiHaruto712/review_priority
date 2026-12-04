"""git の呼び出し（design.md §2.1・§3・§4）

- ログインは HTTP の Basic 認証のヘッダを、git の設定を環境変数（GIT_CONFIG_COUNT・GIT_CONFIG_KEY_n・GIT_CONFIG_VALUE_n）
  で渡す形で付ける。**パスワードとヘッダの値は、コマンドの引数・ログ・記録のファイルに出さない**（エラーの文からも伏せる）。
- 本人のメールアドレス（CONTACT）は送らない。
- エラーの文を見分けやすいよう、git には英語で答えさせる（LC_ALL=C）。
"""

from __future__ import annotations

import base64
import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

logger = logging.getLogger(__name__)

MASK = "***"

# 失敗の種類（design.md §3.4）
CONNECTION = "connection"   # 通信できない：先へ進まずに待つ
RATE_LIMIT = "rate_limit"   # 混んでいる（429・503）：5 分待って同じかたまりを取り直す
INTERRUPTED = "interrupted" # 転送の途中で切れた：5 分待って同じものを取り直す（2026-12-04 本番の clone の失敗を受けて追加）
OTHER = "other"             # 時間切れ・そのほか：かたまりを半分に割って取り直す

# 「通信できない」を示す git（curl）のエラーの文（design.md §3.4 の例に、macOS でよく出る形を足した）
CONNECTION_PATTERNS = [
    r"Could not resolve host",
    r"Could not resolve proxy",
    r"Failed to connect to",
    r"Couldn't connect to server",
    r"Connection reset",
    r"Connection refused",
    r"Connection timed out",
    r"Network is unreachable",
    r"No route to host",
    r"SSL_ERROR_SYSCALL",
    r"Recv failure",
    r"Send failure",
]
_CONN_RX = re.compile("|".join(CONNECTION_PATTERNS), re.I)

# 「転送の途中で切れた」を示す文（2026-12-04 追加）。本番で 4 か所同時に clone したとき、3 か所がこれで失敗し、
# 「そのほか」扱いで飛ばされた（typo3_cms・wikimedia_mediawiki_core は curl 92 の HTTP/2 の文、qtbase は curl 18 の文）。
# 相手には届いているので「通信できない」ではない。待って同じものを取り直す
INTERRUPTED_PATTERNS = [
    r"HTTP/2 stream \d+ was not closed cleanly",
    r"transfer closed with outstanding read data remaining",
    r"unexpected disconnect while reading sideband packet",
    r"early EOF",
]
_INTR_RX = re.compile("|".join(INTERRUPTED_PATTERNS), re.I)
_HTTP_RX = re.compile(r"returned error: (\d{3})")
_RATE_RX = re.compile(r"\b(Too Many Requests|Service Unavailable)\b", re.I)


@dataclass
class GitResult:
    returncode: int
    stdout: str
    stderr: str        # 伏せ字にした後の文
    seconds: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and not self.timed_out

    @property
    def http_status(self) -> Optional[int]:
        m = _HTTP_RX.search(self.stderr or "")
        return int(m.group(1)) if m else None

    def tail(self, n: int = 300) -> str:
        """記録に残すエラーの文の末尾（1 行にまとめる）"""
        s = " | ".join(x.strip() for x in (self.stderr or "").strip().splitlines() if x.strip())
        if self.timed_out:
            s = (s + " | " if s else "") + "時間の上限を超えた"
        return s[-n:]


def classify(res: GitResult) -> str:
    """失敗の種類を見分ける（design.md §3.4）"""
    if res.timed_out:
        return OTHER
    status = res.http_status
    if status in (429, 503) or _RATE_RX.search(res.stderr or ""):
        return RATE_LIMIT
    if _INTR_RX.search(res.stderr or "") and not _CONN_RX.search(res.stderr or ""):
        return INTERRUPTED
    if _CONN_RX.search(res.stderr or ""):
        return CONNECTION
    return OTHER


class Credentials:
    """ログインのヘッダ。値は環境変数でだけ git に渡し、伏せ字の対象として覚えておく"""

    def __init__(self, username: str, password: str):
        if not (username and password):
            raise ValueError("ユーザー名とパスワードが要ります")
        self._token = base64.b64encode(f"{username}:{password}".encode()).decode()
        self._secrets = [s for s in (self._token, password) if s]

    @classmethod
    def from_env(cls, prefix: str) -> "Credentials":
        user, pwd = os.getenv(f"{prefix}_USERNAME"), os.getenv(f"{prefix}_PASSWORD")
        if not (user and pwd):
            raise ValueError(f"ログインが要る取得先ですが、.env の {prefix}_USERNAME / {prefix}_PASSWORD がありません")
        return cls(user, pwd)

    def header(self) -> str:
        return f"Authorization: Basic {self._token}"

    def redact(self, text: str) -> str:
        for s in self._secrets:
            text = text.replace(s, MASK)
        return text


def redact(text: str, creds: Optional[Credentials]) -> str:
    """記録に残す前に、ログインの値を伏せ、出力先の絶対パスを相対パスにする（§2.1・§5.1）"""
    text = creds.redact(text) if (creds and text) else (text or "")
    return strip_paths(text)


# 出力先の絶対パス（末尾に区切りを付けたもの）。エラーの文の中のこれを消して、出力先からの相対パスにする（§5.1）。
# 2026-12-04 の試しで、clone の失敗の文に出力先のパスが入っていたため足した
_RELATIVE_BASES: List[str] = []


def set_relative_base(base: Path) -> None:
    """出力先を登録する。書いたままの形と、シンボリックリンクを解いた形（/private/… など）の両方を消す"""
    for p in {os.path.abspath(base), os.path.realpath(base)}:
        prefix = p.rstrip(os.sep) + os.sep
        if prefix not in _RELATIVE_BASES:
            _RELATIVE_BASES.append(prefix)
    _RELATIVE_BASES.sort(key=len, reverse=True)


def strip_paths(text: str) -> str:
    for prefix in _RELATIVE_BASES:
        text = text.replace(prefix, "")
    return text


def git_env(creds: Optional[Credentials]) -> Dict[str, str]:
    """git に渡す環境変数。ログインのヘッダはここでだけ渡す（引数には入れない）"""
    env = dict(os.environ)
    # 前から設定されている GIT_CONFIG_* は引き継がない（数がずれるのを避ける）
    for k in list(env):
        if k.startswith("GIT_CONFIG_KEY_") or k.startswith("GIT_CONFIG_VALUE_") or k == "GIT_CONFIG_COUNT":
            del env[k]
    env.update({"GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "", "SSH_ASKPASS": "", "LC_ALL": "C", "LANG": "C"})
    cfg = [("protocol.version", "2")]
    if creds is not None:
        cfg.append(("http.extraHeader", creds.header()))
    env["GIT_CONFIG_COUNT"] = str(len(cfg))
    for i, (k, v) in enumerate(cfg):
        env[f"GIT_CONFIG_KEY_{i}"] = k
        env[f"GIT_CONFIG_VALUE_{i}"] = v
    return env


def run_git(args: Sequence[str], *, git_dir: Optional[Path] = None, creds: Optional[Credentials] = None,
            timeout: Optional[float] = None, stdin: Optional[str] = None) -> GitResult:
    cmd = ["git"]
    if git_dir is not None:
        cmd += ["--git-dir", str(git_dir)]
    cmd += list(args)
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=timeout, env=git_env(creds))
        return GitResult(p.returncode, p.stdout, redact(p.stderr, creds), time.monotonic() - t0)
    except subprocess.TimeoutExpired as e:
        err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return GitResult(-1, "", redact(err, creds), time.monotonic() - t0, timed_out=True)
    except OSError as e:
        return GitResult(-1, "", redact(f"{type(e).__name__}: {e}", creds), time.monotonic() - t0)


# ---- 外部へのアクセスあり ----

def clone_bare(url: str, dest: Path, creds: Optional[Credentials], timeout: float) -> GitResult:
    """git clone --bare --no-tags（design.md §3.1）。途中で落ちたら作りかけを消す"""
    tmp = Path(str(dest) + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    res = run_git(["clone", "--bare", "--no-tags", url, str(tmp)], creds=creds, timeout=timeout)
    if res.ok:
        os.replace(tmp, dest)
    elif tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    return res


def ls_remote(url: str, creds: Optional[Credentials], pattern: str, timeout: float) -> GitResult:
    """git ls-remote <URL> <pattern>（protocol v2 なので refs/changes/ に絞って問い合わせる）"""
    return run_git(["ls-remote", url, pattern], creds=creds, timeout=timeout)


def parse_ls_remote(stdout: str, only_patch_sets: bool = True) -> Dict[str, str]:
    """ls-remote の出力を ref → SHA にする。only_patch_sets なら版の ref だけ（/meta などは除く）"""
    rx = re.compile(r"^refs/changes/\d{2}/\d+/\d+$")
    out = {}
    for line in stdout.splitlines():
        p = line.split("\t")
        if len(p) == 2 and (not only_patch_sets or rx.match(p[1])):
            out[p[1]] = p[0]
    return out


def fetch_refs(git_dir: Path, url: str, refs: Sequence[str], creds: Optional[Credentials],
               timeout: float) -> GitResult:
    """版の ref を同じ名前のまま手元に置く（design.md §3.3）。ref の指定は標準入力で渡す"""
    spec = "".join(f"{r}:{r}\n" for r in refs)
    return run_git(["fetch", "--no-tags", "--no-auto-gc", "--no-write-fetch-head", "--stdin", url],
                   git_dir=git_dir, creds=creds, timeout=timeout, stdin=spec)


# ---- 外部へのアクセスなし ----

def set_config(git_dir: Path, key: str, value: str) -> GitResult:
    return run_git(["config", key, value], git_dir=git_dir)


def local_refs(git_dir: Path, prefix: str = "refs/changes/") -> Dict[str, str]:
    """手元の ref → 指すコミットの SHA"""
    res = run_git(["for-each-ref", "--format=%(objectname) %(refname)", prefix], git_dir=git_dir)
    if not res.ok:
        raise RuntimeError(f"for-each-ref に失敗: {res.tail()}")
    out = {}
    for line in res.stdout.splitlines():
        sha, _, ref = line.partition(" ")
        if ref:
            out[ref] = sha
    return out


def existing_objects(git_dir: Path, names: Iterable[str]) -> Set[str]:
    """手元にあるもの（SHA または ref の名前）だけを返す（git cat-file --batch-check）"""
    names = [n for n in names if n]
    if not names:
        return set()
    res = run_git(["cat-file", "--batch-check=%(objectname) %(objecttype)"], git_dir=git_dir,
                  stdin="".join(f"{n}\n" for n in names))
    if res.returncode != 0:
        raise RuntimeError(f"cat-file に失敗: {res.tail()}")
    lines = res.stdout.splitlines()
    if len(lines) != len(names):
        raise RuntimeError(f"cat-file の行の数が合わない（{len(lines)} / {len(names)}）")
    return {n for n, line in zip(names, lines) if not line.endswith(" missing")}


def pack_refs(git_dir: Path) -> GitResult:
    return run_git(["pack-refs", "--all"], git_dir=git_dir)


def repack_geometric(git_dir: Path) -> GitResult:
    return run_git(["repack", "-d", "--geometric=2"], git_dir=git_dir)


def gc(git_dir: Path) -> GitResult:
    return run_git(["gc"], git_dir=git_dir)


def dir_size(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.lstat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


def free_bytes(path: Path) -> int:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def git_version() -> str:
    res = run_git(["--version"])
    return res.stdout.strip()


def objects_pack_size(git_dir: Path) -> int:
    return dir_size(Path(git_dir) / "objects")
