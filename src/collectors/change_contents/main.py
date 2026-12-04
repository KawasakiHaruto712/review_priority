"""Change の各版の中身を git で手元に揃える（design.md）

  python -m src.collectors.change_contents.main --out <出力先> [--repos qtbase go …] [--plan-only] [--verify-only] [--src <JSON の場所>]

  --plan-only    §3.2 まで（取る一覧と件数を出すだけ。外部へは git ls-remote をリポジトリごとに 1 回）
  --verify-only  §4 だけ（外部へのアクセスなし）

4 か所の取得先は並べて回し、Qt の 3 件は同じ取得先なので順番に回す（§3.3）。
失敗しても止めず、記録して最後に取り直す。通信が切れている間は先へ進まずに待つ（§3.4）。
記録には出力先からの相対パスだけを書く（§5.1）。
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.collectors.change_contents import config as C
from src.collectors.change_contents import git_ops
from src.collectors.change_contents import targets as T
from src.collectors.change_contents.fetcher import GB, Pacer, RepoFetcher, Settings
from src.collectors.change_contents.ledger import Ledger, LockHeld, now_str

logger = logging.getLogger(__name__)

# 親の有無を確かめるとき、git cat-file に 1 回で渡す本数
VERIFY_CHUNK = 200_000


# ---- §4 の確かめ（外部へのアクセスなし）----

def verify(repo: str, rows: List[T.Target], git_dir: Path, ledger: Ledger,
           on_gerrit: Optional[Dict[str, str]], ops=git_ops) -> Dict[str, int]:
    """表の全行を「取れた／取れない（理由つき）」のどちらかにし、missing.csv と件数を返す"""
    local = ops.local_refs(git_dir) if git_dir.exists() else {}
    fails = ledger.last_failures(repo)
    missing: List[Dict] = []
    counts = {"n_versions": len(rows), "ok": 0, "bad_ref": 0, "not_on_gerrit": 0, "not_fetched": 0,
              "sha_mismatch": 0, "parent_not_in_json": 0, "parent_missing": 0}
    fetched: List[T.Target] = []
    for t in rows:
        base = {"repo": repo, "change": t.change, "ps": t.ps, "ref": t.ref}
        if not t.ref_ok:
            counts["bad_ref"] += 1
            missing.append({**base, "reason": "ref が版の ref の形でない"})
        elif t.ref in local:
            if local[t.ref] != t.sha:
                counts["sha_mismatch"] += 1
                missing.append({**base, "reason": f"SHA が違う（手元 {local[t.ref]}・JSON {t.sha}）"})
            else:
                fetched.append(t)
        elif on_gerrit is not None and t.ref not in on_gerrit:
            counts["not_on_gerrit"] += 1
            missing.append({**base, "reason": "Gerrit に無い"})
        else:
            counts["not_fetched"] += 1
            missing.append({**base, "reason": "取れない: " + fails.get(t.ref, "記録なし（まだ取っていない）")})
    parents = sorted({t.parent for t in fetched if t.parent})
    have = set()
    for i in range(0, len(parents), VERIFY_CHUNK):
        have |= ops.existing_objects(git_dir, parents[i:i + VERIFY_CHUNK])
    for t in fetched:
        base = {"repo": repo, "change": t.change, "ps": t.ps, "ref": t.ref}
        if not t.parent:
            counts["parent_not_in_json"] += 1
            missing.append({**base, "reason": "親が JSON に無い"})
        elif t.parent not in have:
            counts["parent_missing"] += 1
            missing.append({**base, "reason": f"親が無い（{t.parent}）"})
        else:
            counts["ok"] += 1
    ledger.write_missing(repo, missing)
    # 全行がどちらかになっていることの確かめ（§3.4「失敗の記録のない取りこぼしを作らない」）
    assert counts["ok"] + len(missing) == len(rows), "確かめの件数が合わない"
    return counts


# ---- 1 リポジトリ ----

class RepoJob:
    def __init__(self, spec: C.RepoSpec, out: Path, src: Path, ledger: Ledger, pacer: Pacer,
                 plan_only: bool, verify_only: bool, workers: int, settings: Optional[Settings] = None,
                 ops=git_ops):
        self.spec = spec
        self.repo = spec.key
        self.out = out
        self.src = src
        self.ledger = ledger
        self.pacer = pacer
        self.plan_only = plan_only
        self.verify_only = verify_only
        self.workers = workers
        self.s = settings or Settings()
        self.ops = ops
        self.git_dir = out / C.git_dir_name(self.repo)
        self.creds: Optional[git_ops.Credentials] = None
        # エラーの文の中の出力先の絶対パスを、記録の前に相対パスにする（§5.1。2026-12-04 試しの後に追加）
        git_ops.set_relative_base(out)

    def _summary(self, **kw) -> None:
        self.ledger.update_summary(self.repo, **kw)

    def run(self) -> None:
        try:
            self.ledger.acquire(self.repo)
        except LockHeld as e:
            logger.error(f"[{self.repo}] 始めません: {e}")
            self._summary(status="skipped_lock", note=str(e))
            return
        try:
            self._run()
        except Exception as e:  # 1 リポジトリの不具合で全体を止めない。記録して次へ
            logger.exception(f"[{self.repo}] 途中で失敗しました: {type(e).__name__}")
            self._summary(status="error", note=git_ops.redact(f"{type(e).__name__}: {e}", self.creds)[-500:])
        finally:
            self.ledger.release(self.repo)

    def _run(self) -> None:
        started = now_str()
        rows, bad_json = T.load_or_build(self.src, self.out, self.repo,
                                         rebuild=not self.verify_only, workers=self.workers)
        self._summary(started_at=started, targets_csv=f"targets_{self.repo}.csv", n_versions=len(rows),
                      n_bad_ref=sum(1 for t in rows if not t.ref_ok), n_bad_json=len(bad_json),
                      bad_json_files=[b[0] for b in bad_json][:50])
        if self.verify_only:
            counts = verify(self.repo, rows, self.git_dir, self.ledger, self.ledger.read_ls_remote(self.repo), self.ops)
            self._summary(status="verified", verify=counts)
            logger.info(f"[{self.repo}] 確かめ: {counts}")
            return

        if self.spec.auth_env:
            self.creds = git_ops.Credentials.from_env(self.spec.auth_env)

        fetcher = RepoFetcher(self.spec, self.git_dir, self.ledger, self.pacer, self.creds, self.s, self.ops)
        # §3.2 Gerrit にある版の ref の一覧（リポジトリごとに 1 回）
        out = fetcher.request("ls-remote", "", 0, lambda: self.ops.ls_remote(self.spec.url, self.creds, "refs/changes/*",
                                                                             self.s.ls_remote_timeout))
        if not out.ok:
            logger.error(f"[{self.repo}] ls-remote が取れません。このリポジトリは記録して飛ばします: {out.reason[-200:]}")
            self._summary(status="ls_remote_failed", note=out.reason[-500:])
            return
        on_gerrit = self.ops.parse_ls_remote(out.result.stdout)
        self.ledger.write_ls_remote(self.repo, on_gerrit)
        local = self.ops.local_refs(self.git_dir) if self.git_dir.exists() else {}
        valid = [t for t in rows if t.ref_ok]
        not_on_gerrit = [t for t in valid if t.ref not in on_gerrit and t.ref not in local]
        to_fetch = [t.ref for t in valid if t.ref in on_gerrit and t.ref not in local]
        self._summary(ls_remote_refs=len(on_gerrit), not_on_gerrit=len(not_on_gerrit),
                      already_local=sum(1 for t in valid if t.ref in local), planned_fetch=len(to_fetch))
        logger.info(f"[{self.repo}] 版 {len(rows)} 本：Gerrit に無い {len(not_on_gerrit)}・手元にある "
                    f"{len(valid) - len(not_on_gerrit) - len(to_fetch)}・取る {len(to_fetch)}")
        if self.plan_only:
            self._summary(status="planned")
            return

        # §6 空きの容量：始める前に、残りが下限を下回りそうなら始めない
        est = C.EST_GB_PER_100K_REFS * len(to_fetch) / 100_000 * GB
        free = self.ops.free_bytes(self.out)
        if free - est < self.s.min_free_gb * GB:
            msg = (f"空き {free / GB:.1f} GB − 見込み {est / GB:.1f} GB が下限 {self.s.min_free_gb} GB を下回るので、"
                   f"このリポジトリは始めません")
            logger.error(f"[{self.repo}] {msg}")
            self._summary(status="skipped_disk", note=msg)
            return

        # §3.1 clone（まだなければ）
        if not self.git_dir.exists():
            out = fetcher.request("clone", "", 0, lambda: self.ops.clone_bare(self.spec.url, self.git_dir, self.creds,
                                                                               self.s.clone_timeout))
            if not out.ok:
                logger.error(f"[{self.repo}] clone できません。このリポジトリは記録して飛ばします: {out.reason[-200:]}")
                self._summary(status="clone_failed", note=out.reason[-500:])
                return
        self.ops.set_config(self.git_dir, "gc.auto", "0")
        # clone の後にブランチの履歴で入った ref は無いが、念のため手元の一覧を読み直す
        local = self.ops.local_refs(self.git_dir)
        to_fetch = [r for r in to_fetch if r not in local]

        # §3.3・§3.4 取得
        fails = fetcher.run(to_fetch)
        st = fetcher.stats
        self._summary(fetch={"batches": st.batches, "fetch_calls": st.fetch_calls, "splits": st.splits,
                             "connection_waits": st.connection_waits, "rate_limit_waits": st.rate_limit_waits,
                             "interrupted_waits": st.interrupted_waits,
                             "tidies": st.tidies, "tidy_skipped": st.tidy_skipped, "failed_refs": len(fails)})

        # §4 確かめ
        counts = verify(self.repo, rows, self.git_dir, self.ledger, on_gerrit, self.ops)
        logger.info(f"[{self.repo}] 確かめ: {counts}")

        # §3.5 片づけ（空きがリポジトリの大きさ以上あるときだけ）
        size_before = self.ops.dir_size(self.git_dir)
        free = self.ops.free_bytes(self.git_dir)
        if free >= size_before:
            res = self.ops.gc(self.git_dir)
            gc_status = "ok" if res.ok else f"fail: {res.tail(300)}"
        else:
            gc_status = f"skipped（空き {free / GB:.1f} GB < 大きさ {size_before / GB:.1f} GB）"
            logger.warning(f"[{self.repo}] 空きが足りないので git gc を飛ばします")
        self._summary(status="done", finished_at=now_str(), verify=counts, gc=gc_status,
                      size_bytes_before_gc=size_before, size_bytes_after_gc=self.ops.dir_size(self.git_dir))


# ---- 全体 ----

def setup_logging(out: Path) -> None:
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fh = logging.FileHandler(logs / f"change_contents_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)


def run_all(out: Path, src: Path, repos: List[str], plan_only: bool = False, verify_only: bool = False,
            workers: int = 3, settings: Optional[Settings] = None, ops=git_ops) -> Dict:
    s = settings or Settings()
    ledger = Ledger(out)
    if not verify_only:
        free = ops.free_bytes(out)
        if free < s.min_free_gb * GB:
            msg = f"空き {free / GB:.1f} GB が下限 {s.min_free_gb} GB を下回っているので始めません"
            logger.error(msg)
            for r in repos:
                ledger.update_summary(r, status="skipped_disk", note=msg)
            return ledger.read_summary()
    logger.info(f"対象: {repos}（{ops.git_version()}）")
    groups = C.hosts_in_order(repos)

    def run_host(host: str, keys: List[str]) -> None:
        threading.current_thread().name = host
        pacer = Pacer(s.gap)
        for key in keys:
            RepoJob(C.REPOS[key], out, src, ledger, pacer, plan_only, verify_only, workers, s, ops).run()

    with ThreadPoolExecutor(max_workers=max(1, len(groups))) as ex:
        futs = [ex.submit(run_host, h, ks) for h, ks in groups.items()]
        for f in futs:
            f.result()
    summary = ledger.read_summary()
    for r in repos:
        e = summary.get(r, {})
        logger.info(f"[{r}] {e.get('status')}: {e.get('verify', '')}")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Change の各版の中身を git で手元に揃える（design.md）")
    p.add_argument("--out", required=True, type=Path, help="出力先のフォルダ（必須）")
    p.add_argument("--repos", nargs="+", default=C.DEFAULT_REPOS, choices=C.DEFAULT_REPOS)
    p.add_argument("--plan-only", action="store_true", help="§3.2 まで（取る一覧と件数だけ）")
    p.add_argument("--verify-only", action="store_true", help="§4 だけ（外部へのアクセスなし）")
    p.add_argument("--src", type=Path, default=C.DEFAULT_SRC, help="収集済みの JSON の場所")
    p.add_argument("--workers", type=int, default=3, help="JSON を読むプロセスの数（リポジトリごと）")
    a = p.parse_args(argv)
    if a.plan_only and a.verify_only:
        p.error("--plan-only と --verify-only は同時に指定できません")
    out = a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    if not a.verify_only:
        from dotenv import load_dotenv
        load_dotenv()
    run_all(out, a.src.expanduser(), list(a.repos), a.plan_only, a.verify_only, a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
