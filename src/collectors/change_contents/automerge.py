"""マージの版の Auto Merge 側の中身を Gerrit から取り、手元で木にする（design.md §9）

  python -m src.collectors.change_contents.automerge --out <出力先> [--repos qtbase go …] [--plan-only] [--verify-only] [--limit N]

  --plan-only    §9.2 の表と件数だけ（外部へのアクセスなし）
  --verify-only  §9.4・§9.5 だけ（取ってある答えから組み立てて確かめる。外部へのアクセスなし）
  --limit N      リポジトリごとに、まだ取っていないファイルを N 個だけ取る（試し用。§9.5「最初に数十ファイル」）

<出力先> は main.py と同じ（<repo>.git があること）。取得先どうしは並べて回し、Qt の 3 件は順番に回す。
失敗しても止めず、記録して最後に取り直す。通信が切れている間は先へ進まずに待つ（§9.6）。
記録には出力先からの相対パスだけを書く（§5.1）。
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

from src.collectors.change_contents import automerge_build as B
from src.collectors.change_contents import automerge_targets as AT
from src.collectors.change_contents import config as C
from src.collectors.change_contents import git_ops
from src.collectors.change_contents.automerge_client import (CONNECTION, NOT_FOUND, OK, OTHER, RATE_LIMIT,
                                                             DiffClient, DiffResult)
from src.collectors.change_contents.fetcher import GB, Pacer
from src.collectors.change_contents.ledger import Ledger, LockHeld, now_str
from src.common.collect_targets import GERRIT_PROJECTS

logger = logging.getLogger(__name__)

LOG_FIELDS = ["time", "host", "repo", "change", "ps", "path", "result", "http_status", "seconds", "note"]
FAILURE_FIELDS = ["time", "repo", "change", "ps", "path", "reason"]
MISSING_FIELDS = ["repo", "change", "ps", "path", "reason"]
LOG_CSV = "automerge_log.csv"
FAILURES_CSV = "automerge_failures.csv"
MISSING_CSV = "automerge_missing.csv"
VERSION_REASON = "版の中に取れない・合わないファイルがある（中身の取れない版として扱う。§9.5）"


@dataclass
class Settings:
    """定数（design.md §9.6）。テストで小さくできるようにまとめて渡す"""
    rate_limit_wait: float = C.RATE_LIMIT_WAIT_SEC
    rate_limit_retries: int = C.RATE_LIMIT_RETRIES
    final_retries: int = C.FINAL_RETRIES
    final_retry_wait: float = C.FINAL_RETRY_WAIT_SEC
    probe_interval: float = C.CONNECTION_PROBE_INTERVAL
    connection_wait_max: float = C.CONNECTION_WAIT_MAX
    connection_recovery_retries: int = C.CONNECTION_RECOVERY_RETRIES
    wait_note_interval: float = C.CONNECTION_WAIT_NOTE_INTERVAL
    min_free_gb: float = C.MIN_FREE_GB
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep


def host_delay(repo: str) -> float:
    """取得先の間隔（GERRIT_PROJECTS の delay。無ければ 1 秒）"""
    return float(GERRIT_PROJECTS[repo].get("delay") or C.AM_DEFAULT_DELAY_SEC)


def make_client(repo: str, pacer: Pacer) -> DiffClient:
    spec = GERRIT_PROJECTS[repo]
    creds = git_ops.Credentials.from_env(C.REPOS[repo].auth_env) if C.REPOS[repo].auth_env else None
    return DiffClient(spec["host"], spec["path"], pacer, creds)


class AMJob:
    """1 リポジトリの流れ：表 → 取得 → 組み立てと確かめ"""

    def __init__(self, repo: str, out: Path, src: Path, ledger: Ledger, client_factory: Callable[[], DiffClient],
                 plan_only: bool = False, verify_only: bool = False, limit: Optional[int] = None,
                 workers: int = 3, settings: Optional[Settings] = None):
        self.repo = repo
        self.out = Path(out)
        self.src = Path(src)
        self.ledger = ledger
        self.client_factory = client_factory
        self.plan_only = plan_only
        self.verify_only = verify_only
        self.limit = limit
        self.workers = workers
        self.s = settings or Settings()
        self.src_git = self.out / C.git_dir_name(repo)
        self.am_git = self.out / C.am_git_dir_name(repo)
        self.raw = B.RawStore(self.out / f"automerge_raw_{repo}.jsonl.gz")
        self.host = C.REPOS[repo].host
        self.stats: Dict[str, int] = {}

    # ---- 記録 ----
    def _summary(self, **kw) -> None:
        cur = self.ledger.read_summary().get(self.repo, {}).get("automerge", {})
        cur.update(kw)
        self.ledger.update_summary(self.repo, automerge=cur)

    def _log(self, f: AT.AMFile, r: DiffResult, note: str = "") -> None:
        self.ledger.append_csv(LOG_CSV, LOG_FIELDS, [{
            "time": now_str(), "host": self.host, "repo": self.repo, "change": f.change, "ps": f.ps, "path": f.path,
            "result": r.kind, "http_status": r.status or "", "seconds": f"{r.seconds:.2f}",
            "note": git_ops.strip_paths(note or r.error)}])

    def _fail(self, f: AT.AMFile, reason: str) -> None:
        self.ledger.append_csv(FAILURES_CSV, FAILURE_FIELDS, [{
            "time": now_str(), "repo": self.repo, "change": f.change, "ps": f.ps, "path": f.path,
            "reason": git_ops.strip_paths(reason)}])

    def last_failures(self) -> Dict[Tuple[int, int, str], str]:
        out = {}
        for r in self.ledger.read_csv(FAILURES_CSV):
            if r["repo"] == self.repo:
                out[(int(r["change"]), int(r["ps"]), r["path"])] = r["reason"]
        return out

    # ---- 全体 ----
    def run(self) -> None:
        try:
            self.ledger.acquire(f"automerge_{self.repo}")
        except LockHeld as e:
            logger.error(f"[{self.repo}] {e}")
            self._summary(status="skipped_lock", note=str(e))
            return
        try:
            self._run()
        except Exception as e:  # 1 リポジトリの不具合で、ほかの取得先を止めない
            logger.exception(f"[{self.repo}] 不具合で止まりました")
            self._summary(status="error", note=f"{type(e).__name__}: {str(e)[:300]}")
        finally:
            self.raw.close()
            self.ledger.release(f"automerge_{self.repo}")

    def _run(self) -> None:
        rows, n3, bad = AT.build(self.src, self.repo, workers=self.workers)
        AT.write(self.out / f"automerge_targets_{self.repo}.csv", rows)
        cnt = AT.counts(rows)
        logger.info(f"[{self.repo}] 親が 2 つの版 {cnt['versions']}（ファイル 0 個 {cnt['versions_zero_files']}）・"
                    f"一覧のファイル {cnt['files']}・取るファイル {cnt['files_to_fetch']}・親が 3 つ以上 {n3}・読めない JSON {len(bad)}")
        self._summary(started_at=now_str(), targets_csv=f"automerge_targets_{self.repo}.csv",
                      three_or_more_parents=n3, bad_json=len(bad), bad_json_files=[b[0] for b in bad][:50], **cnt)
        if self.plan_only:
            self._summary(status="planned")
            return
        if not self.src_git.exists():
            self._summary(status="no_source_repo", note=f"{C.git_dir_name(self.repo)} がありません（先に main.py で取る）")
            logger.error(f"[{self.repo}] {C.git_dir_name(self.repo)} がありません")
            return
        if not self.verify_only:
            self.raw.repair()
            self.fetch_all(rows)
            self.raw.close()
        self.build_all(rows)

    # ---- 取得（§9.6）----
    def fetch_all(self, rows: List[AT.AMFile]) -> None:
        done = self.raw.keys()
        todo = [f for f in rows if f.path and f.fetch and f.key not in done]
        if self.limit is not None:
            todo = todo[: self.limit]
        logger.info(f"[{self.repo}] 取る {len(todo)} ファイル（取り済み {len(done)}）")
        client = self.client_factory()
        self.stats = {"requests": 0, "ok": 0, "connection_waits": 0, "rate_limit_waits": 0}
        failed = self._pass(client, todo)
        for i in range(self.s.final_retries):
            if not failed:
                break
            logger.info(f"[{self.repo}] 取れなかった {len(failed)} ファイルを {self.s.final_retry_wait:.0f} 秒後に取り直す"
                        f"（{i + 1}/{self.s.final_retries}）")
            self.s.sleep(self.s.final_retry_wait)
            failed = self._pass(client, failed)
        self._summary(fetch={**self.stats, "failed_files": len(failed)}, fetched_at=now_str())

    def _pass(self, client: DiffClient, files: List[AT.AMFile]) -> List[AT.AMFile]:
        failed = []
        for i, f in enumerate(files, 1):
            reason = self._get_one(client, f)
            if reason is not None:
                self._fail(f, reason)
                failed.append(f)
            if i % 500 == 0:
                logger.info(f"[{self.repo}] {i}/{len(files)} ファイル（失敗 {len(failed)}）")
        return failed

    def _get_one(self, client: DiffClient, f: AT.AMFile) -> Optional[str]:
        """1 ファイルを取る。取れたら None、取れなければ理由"""
        rl = 0
        recov = 0
        while True:
            r = client.get_diff(f.change, f.ps, f.path)     # 版の番号で指す（SHA だと同じコミットの版が 2 つあると 404。2026-12-08）
            self.stats["requests"] += 1
            self._log(f, r)
            if r.kind == OK:
                self.raw.append(f, r.diff)
                self.stats["ok"] += 1
                return None
            if r.kind == CONNECTION:
                if recov >= self.s.connection_recovery_retries:
                    return f"通信が戻った後も失敗が続いた: {r.error}"
                self.stats["connection_waits"] += 1
                if not self._wait_for_connection(client):
                    return f"{self.s.connection_wait_max / 3600:.0f} 時間待っても通信が戻らない: {r.error}"
                recov += 1
                continue
            if r.kind == RATE_LIMIT and rl < self.s.rate_limit_retries:
                rl += 1
                self.stats["rate_limit_waits"] += 1
                logger.warning(f"[{self.repo}] 混んでいる（{r.status}）。{self.s.rate_limit_wait:.0f} 秒待って取り直す（{rl}）")
                self.s.sleep(self.s.rate_limit_wait)
                continue
            return r.error or r.kind

    def _wait_for_connection(self, client: DiffClient) -> bool:
        """通信が戻るまで先へ進まずに待つ（change_collector.py と同じ考え方。時間は起きていた時間で測る）"""
        start = self.s.clock()
        last_note = start
        logger.warning(f"[{self.repo}] 通信できません。戻るまで待ちます")
        while self.s.clock() - start < self.s.connection_wait_max:
            self.s.sleep(self.s.probe_interval)
            if client.probe():
                logger.warning(f"[{self.repo}] 通信が戻りました（{(self.s.clock() - start) / 60:.0f} 分待ちました）")
                return True
            now = self.s.clock()
            if now - last_note >= self.s.wait_note_interval:
                logger.warning(f"[{self.repo}] 通信が戻るのを待っています（{(now - start) / 60:.0f} 分経過）")
                last_note = now
        return False

    # ---- 組み立てと確かめ（§9.4・§9.5）----
    def build_all(self, rows: List[AT.AMFile]) -> None:
        B.init_am_repo(self.am_git, self.src_git)
        versions = AT.by_version(rows)
        need: Dict[Tuple[int, int], Set[str]] = {k: {f.path for f in fs if f.path and f.fetch} for k, fs in versions.items()}
        buffers: Dict[Tuple[int, int], Dict[str, Dict]] = {}
        built: Dict[Tuple[int, int], B.VersionBuild] = {}

        def finish(k: Tuple[int, int]) -> None:
            built[k] = B.build_version(self.am_git, versions[k], buffers.pop(k, {}))

        # 取るファイルの無い版（ファイル 0 個・追加／コピー／バイナリだけ）は答えを待たずに作る
        for k, n in need.items():
            if not n:
                finish(k)
        # 答えを前から読み、版のファイルがそろったら作る（同じファイルが 2 回あれば後のもの）
        for rec in self.raw.iter_records():
            k = (int(rec["change"]), int(rec["ps"]))
            if k not in need or k in built or rec["path"] not in need[k]:
                continue
            buffers.setdefault(k, {})[rec["path"]] = rec["diff"]
            if len(buffers[k]) == len(need[k]):
                finish(k)
        fails = self.last_failures()
        missing: List[Dict] = []
        for k, fs in versions.items():
            if k in built:
                continue
            got = buffers.get(k, {})
            probs = [(p, "取れない: " + fails.get((k[0], k[1], p), "記録なし（まだ取っていない）"))
                     for p in sorted(need[k] - set(got))]
            built[k] = B.VersionBuild(False, C.am_ref(*k), file_problems=probs)
            B.delete_ref(self.am_git, C.am_ref(*k))
        n_ok = 0
        reasons: Dict[str, int] = {}
        for k in sorted(built):
            b = built[k]
            if b.ok:
                n_ok += 1
                continue
            for p, why in b.file_problems:
                missing.append({"repo": self.repo, "change": k[0], "ps": k[1], "path": p, "reason": why})
                head = why.split("（")[0].split(":")[0]
                reasons[head] = reasons.get(head, 0) + 1
            if b.error:
                missing.append({"repo": self.repo, "change": k[0], "ps": k[1], "path": "", "reason": "木が作れない: " + b.error})
                reasons["木が作れない"] = reasons.get("木が作れない", 0) + 1
            missing.append({"repo": self.repo, "change": k[0], "ps": k[1], "path": "", "reason": VERSION_REASON})
        self.ledger.rewrite_csv_for_repo(MISSING_CSV, MISSING_FIELDS, self.repo, missing)
        n_bad = len(built) - n_ok
        # 全部の版が「作れた／作れない（理由つき）」のどちらかになっていることの確かめ（§9.5 の取りこぼし）
        assert n_ok + n_bad == len(versions), "版の数が合わない"
        status = "verified" if self.verify_only else "done"
        self._summary(status=status, verify={"versions": len(versions), "built": n_ok, "unavailable": n_bad,
                                             "file_problems": reasons}, finished_at=now_str())
        logger.info(f"[{self.repo}] Auto Merge の木：作れた {n_ok}・作れない {n_bad}（理由 {reasons}）")


# ---- 全体 ----

def setup_logging(out: Path) -> None:
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(threadName)s %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    fh = logging.FileHandler(logs / f"automerge_{datetime.now():%Y%m%d_%H%M%S}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)


def run_all(out: Path, src: Path, repos: List[str], plan_only: bool = False, verify_only: bool = False,
            limit: Optional[int] = None, workers: int = 3, settings: Optional[Settings] = None,
            client_factory: Optional[Callable[[str, Pacer], DiffClient]] = None) -> Dict:
    s = settings or Settings()
    ledger = Ledger(out)
    git_ops.set_relative_base(out)
    if not (plan_only or verify_only):
        free = git_ops.free_bytes(out)
        if free < s.min_free_gb * GB:
            msg = f"空き {free / GB:.1f} GB が下限 {s.min_free_gb} GB を下回っているので始めません"
            logger.error(msg)
            for r in repos:
                ledger.update_summary(r, automerge={"status": "skipped_disk", "note": msg})
            return ledger.read_summary()
    factory = client_factory or make_client
    groups = C.hosts_in_order(repos)
    logger.info(f"対象: {repos}（{git_ops.git_version()}）")

    def run_host(host: str, keys: List[str]) -> None:
        threading.current_thread().name = host
        pacer = Pacer(max(host_delay(k) for k in keys), clock=s.clock, sleep=s.sleep)
        for key in keys:
            AMJob(key, out, src, ledger, lambda k=key: factory(k, pacer), plan_only, verify_only, limit,
                  workers, s).run()

    with ThreadPoolExecutor(max_workers=max(1, len(groups))) as ex:
        for fut in [ex.submit(run_host, h, ks) for h, ks in groups.items()]:
            fut.result()
    summary = ledger.read_summary()
    for r in repos:
        e = summary.get(r, {}).get("automerge", {})
        logger.info(f"[{r}] {e.get('status')}: {e.get('verify', '')}")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="マージの版の Auto Merge 側を Gerrit から取り、手元で木にする（design.md §9）")
    p.add_argument("--out", required=True, type=Path, help="出力先のフォルダ（main.py と同じ。<repo>.git があること）")
    p.add_argument("--repos", nargs="+", default=C.DEFAULT_REPOS, choices=C.DEFAULT_REPOS)
    p.add_argument("--plan-only", action="store_true", help="§9.2 の表と件数だけ（外部へのアクセスなし）")
    p.add_argument("--verify-only", action="store_true", help="§9.4・§9.5 だけ（外部へのアクセスなし）")
    p.add_argument("--limit", type=int, default=None, help="リポジトリごとに、まだ取っていないファイルを N 個だけ取る（試し用）")
    p.add_argument("--src", type=Path, default=C.DEFAULT_SRC, help="収集済みの JSON の場所")
    p.add_argument("--workers", type=int, default=3, help="JSON を読むプロセスの数")
    a = p.parse_args(argv)
    if a.plan_only and a.verify_only:
        p.error("--plan-only と --verify-only は同時に指定できません")
    out = a.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    if not (a.plan_only or a.verify_only):
        from dotenv import load_dotenv
        load_dotenv()
    run_all(out, a.src.expanduser(), list(a.repos), a.plan_only, a.verify_only, a.limit, a.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
