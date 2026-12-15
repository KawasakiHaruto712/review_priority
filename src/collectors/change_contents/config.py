"""取得先・定数（design.md §2.1・§3・§5.2・§6）"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from src.config.path import DEFAULT_DATA_DIR


@dataclass(frozen=True)
class RepoSpec:
    """1 リポジトリの取得先（design.md §2.1）"""
    key: str                 # 収集済みのデータのフォルダ名
    url: str                 # 取得の URL（JSON の各版の fetch に書かれたもの）
    host: str                # 取得先（間隔を空ける単位。同じ取得先は順番に回す）
    auth_env: Optional[str]  # ログインが要るなら .env の接頭辞（<接頭辞>_USERNAME / <接頭辞>_PASSWORD）


# design.md §2.1。Qt は /a/ の URL でログインする（ログインなしでは ls-remote が通らない。2026-12-03 確認）
REPOS: Dict[str, RepoSpec] = {
    "qtbase": RepoSpec("qtbase", "https://codereview.qt-project.org/a/qt/qtbase", "qt", "QT_GERRIT"),
    "qtcreator": RepoSpec("qtcreator", "https://codereview.qt-project.org/a/qt-creator/qt-creator", "qt", "QT_GERRIT"),
    "qtdeclarative": RepoSpec("qtdeclarative", "https://codereview.qt-project.org/a/qt/qtdeclarative", "qt", "QT_GERRIT"),
    "wikimedia_mediawiki_core": RepoSpec("wikimedia_mediawiki_core", "https://gerrit.wikimedia.org/r/mediawiki/core",
                                         "wikimedia", None),
    "go": RepoSpec("go", "https://go.googlesource.com/go", "go", None),
    "typo3_cms": RepoSpec("typo3_cms", "https://review.typo3.org/Packages/TYPO3.CMS", "typo3", None),
}

# 既定の対象と順番。同じ取得先（Qt）の中はこの順に回す（design.md §3.3：qtbase → qtcreator → qtdeclarative）
DEFAULT_REPOS: List[str] = list(REPOS)

# 収集済みの JSON の場所（design.md §5。--src で変えられる）
DEFAULT_SRC = DEFAULT_DATA_DIR / "openstack_collected"

# ---- 取得（design.md §3.3・§3.4）----
BATCH_REFS = 1000              # 1 回の fetch で取る ref の本数
GAP_SEC = 30                   # 取得先ごとに、1 回の問い合わせが終わってから次を送るまでの秒数
RATE_LIMIT_WAIT_SEC = 300      # 429・503 のときに待つ秒数
RATE_LIMIT_RETRIES = 3         # 429・503 で同じかたまりを取り直す回数
INTERRUPTED_WAIT_SEC = 300     # 転送の途中で切れたときに待つ秒数（2026-12-04 追加。design.md §3.4）
INTERRUPTED_RETRIES = 3        # 転送の途中で切れたときに同じものを取り直す回数（同上）
FINAL_RETRIES = 2              # 全部を 1 周したあとの取り直しの回数
FINAL_RETRY_WAIT_SEC = 300     # 取り直しの前に空ける秒数（§3.4「5 分空けて」。2026-12-04 実装で定数にした）
RETRY_BATCH_REFS = 100         # 取り直しのときの 1 かたまりの本数
FETCH_TIMEOUT_SEC = 1800       # 1 回の fetch の時間の上限
CLONE_TIMEOUT_SEC = 3 * 3600   # clone の時間の上限（2026-12-04 実装で追加。clone は 1 回で履歴全体を取るので fetch より長くとる）
LS_REMOTE_TIMEOUT_SEC = 1800   # ls-remote の時間の上限（2026-12-04 実装で追加。2026-12-03 の確認では Qt でも数分）

# 通信が切れている間は先へ進まずに待つ（design.md §3.4。前の収集のコード change_collector.py と同じ値）
CONNECTION_PROBE_INTERVAL = 60         # 戻ったかを確かめる問い合わせの間隔（秒）
CONNECTION_WAIT_MAX = 12 * 3600        # これだけ待っても戻らなければ、記録して次のかたまりへ進む
CONNECTION_RECOVERY_RETRIES = 3        # 戻った後も同じかたまりが通信のことで失敗し続けるときの打ち切り回数
CONNECTION_WAIT_NOTE_INTERVAL = 600    # 待っている間、この間隔ごとに「待っている」とログに出す

# 軽い整理（design.md §3.3）
TIDY_EVERY_BATCHES = 20        # リポジトリごとに、この数のかたまりを取るごとに pack-refs と geometric repack を行う

# ---- 空きの容量（design.md §6）----
MIN_FREE_GB = 10               # 空きの下限
# リポジトリを始める前の「下回りそうか」の見込みに使う、ref 10 万本あたりの大きさ（GB）。
# §6 の見積もりの上限（全体 35 GB ÷ 約 173 万本）から。2026-12-04 実装で追加。小さい試しの結果で直す
EST_GB_PER_100K_REFS = 2.0

# ---- 出力（design.md §5.1）----
LOCK_SUFFIX = ".lock"

# ---- マージの版の Auto Merge 側（design.md §9。2026-12-08 追加）----
# 問い合わせの間隔は前の収集のコード（change_collector.py の DEFAULT_REQUEST_DELAY）と同じ 1 秒。
# 取得先に delay があればそれ（Wikimedia は 8 秒。src/utils/constants.py の GERRIT_PROJECTS）
AM_DEFAULT_DELAY_SEC = 1.0
AM_CONNECT_TIMEOUT_SEC = 30         # 1 回の問い合わせの、つながるまでの上限
AM_READ_TIMEOUT_SEC = 180           # 1 回の問い合わせの、答えを受け取るまでの上限（大きなファイルがあるので長め）
AM_PROBE_PATH = "/config/server/version"   # 通信が戻ったかの確かめ（change_collector.py と同じ）
# User-Agent。本人のメールアドレス（CONTACT）は入れない（design.md §2.1・§9.3）
AM_USER_AGENT = "review-priority-research/1.0 (academic study of code review)"
AM_RAW_FLUSH_EVERY = 50             # 答えの保存を、この件数ごとに閉じて書き切る（途中で落ちても失うのは最後の数件だけ）
# 組み立てた Auto Merge のコミットの作者・日時（固定。同じ中身なら同じコミットになるように）
AM_COMMIT_IDENT = ("automerge", "automerge@localhost")
AM_COMMIT_DATE = "946684800 +0000"  # 2000-01-01T00:00:00Z
AM_REF_PREFIX = "refs/automerge"


def am_git_dir_name(repo: str) -> str:
    """Auto Merge 側を置くベアリポジトリの名前（出力先からの相対パス。§9.4）"""
    return f"automerge_{repo}.git"


def am_ref(change: int, ps: int) -> str:
    """refs/automerge/<下 2 桁>/<Change の番号>/<版の番号>（§9.4）"""
    return f"{AM_REF_PREFIX}/{change % 100:02d}/{change}/{ps}"


def git_dir_name(repo: str) -> str:
    """出力先の中のベアリポジトリの名前（出力先からの相対パス。§5.1）"""
    return f"{repo}.git"


def hosts_in_order(repos: List[str]) -> Dict[str, List[str]]:
    """取得先ごとに、回す順に並べたリポジトリの一覧（design.md §3.3）"""
    out: Dict[str, List[str]] = {}
    for key in DEFAULT_REPOS:
        if key in repos:
            out.setdefault(REPOS[key].host, []).append(key)
    return out


def out_path(out: Path, *parts: str) -> Path:
    return Path(out).joinpath(*parts)
