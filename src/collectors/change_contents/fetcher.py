"""1,000 本ずつの取得・間隔・失敗の扱い・軽い整理（design.md §3.3・§3.4）

失敗の種類ごとの扱い（§3.4。前の収集のコード change_collector.py の考え方に合わせた）：
  通信できない   先へ進まない。CONNECTION_PROBE_INTERVAL ごとに軽い問い合わせ（ls-remote <URL> HEAD）を送り、
                 通れば同じかたまりを取り直す。戻った後も通信のことで失敗し続けるのは CONNECTION_RECOVERY_RETRIES 回まで。
                 CONNECTION_WAIT_MAX 待っても戻らなければ、そのかたまりを記録して次へ進む。
  混んでいる     429・503。RATE_LIMIT_WAIT_SEC 待って同じかたまりを取り直す（RATE_LIMIT_RETRIES 回まで）。
                 それでも失敗なら「そのほか」と同じに扱う。
  途中で切れた   転送の途中で切れた（curl 92・18、early EOF など。2026-12-04 追加）。INTERRUPTED_WAIT_SEC 待って
                 同じものを取り直す（INTERRUPTED_RETRIES 回まで）。それでも失敗なら「そのほか」と同じに扱う
                 （fetch は割って取り直す。clone は記録してそのリポジトリを飛ばす）。
  そのほか       時間切れを含む。かたまりを半分に割ってすぐ取り直す（間隔は守る）。1 本でも取れない ref だけを記録する。
待った時間は time.monotonic で測る（パソコンが眠っていた時間は数えない）。眠っている間は「通信できない」として待つだけ。

外部への問い合わせ（clone・ls-remote・fetch・待っている間の確かめ）は、すべて取得先ごとの Pacer を通し、
1 回が終わってから GAP_SEC 空けて次を送る。
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

from src.collectors.change_contents import config as C
from src.collectors.change_contents import git_ops
from src.collectors.change_contents.git_ops import CONNECTION, INTERRUPTED, RATE_LIMIT, GitResult, classify
from src.collectors.change_contents.ledger import Ledger

logger = logging.getLogger(__name__)

GB = 1_000_000_000


class Pacer:
    """取得先ごとに、1 回の問い合わせが終わってから gap 秒空けて次を送る"""

    def __init__(self, gap: float = C.GAP_SEC, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self.gap = gap
        self.clock = clock
        self.sleep = sleep
        self._last_end: Optional[float] = None

    def call(self, fn: Callable[[], GitResult]) -> GitResult:
        if self._last_end is not None:
            wait = self.gap - (self.clock() - self._last_end)
            if wait > 0:
                self.sleep(wait)
        try:
            return fn()
        finally:
            self._last_end = self.clock()


@dataclass
class Settings:
    """定数（design.md §5.2）。テストで小さくできるようにまとめて渡す"""
    gap: float = C.GAP_SEC
    batch_refs: int = C.BATCH_REFS
    rate_limit_wait: float = C.RATE_LIMIT_WAIT_SEC
    rate_limit_retries: int = C.RATE_LIMIT_RETRIES
    interrupted_wait: float = C.INTERRUPTED_WAIT_SEC
    interrupted_retries: int = C.INTERRUPTED_RETRIES
    final_retries: int = C.FINAL_RETRIES
    final_retry_wait: float = C.FINAL_RETRY_WAIT_SEC
    retry_batch_refs: int = C.RETRY_BATCH_REFS
    fetch_timeout: float = C.FETCH_TIMEOUT_SEC
    clone_timeout: float = C.CLONE_TIMEOUT_SEC
    ls_remote_timeout: float = C.LS_REMOTE_TIMEOUT_SEC
    probe_interval: float = C.CONNECTION_PROBE_INTERVAL
    connection_wait_max: float = C.CONNECTION_WAIT_MAX
    connection_recovery_retries: int = C.CONNECTION_RECOVERY_RETRIES
    wait_note_interval: float = C.CONNECTION_WAIT_NOTE_INTERVAL
    tidy_every_batches: int = C.TIDY_EVERY_BATCHES
    min_free_gb: float = C.MIN_FREE_GB


@dataclass
class Outcome:
    """1 回の問い合わせの、待ち・取り直しを済ませた後の結果"""
    result: GitResult
    ok: bool
    kind: Optional[str] = None      # 失敗の種類（成功なら None）
    split: bool = False             # True なら「そのほか」として割って取り直す
    reason: str = ""                # 記録に残す理由（失敗のとき）


@dataclass
class FetchStats:
    batches: int = 0
    fetch_calls: int = 0
    tidies: int = 0
    tidy_skipped: int = 0
    connection_waits: int = 0
    rate_limit_waits: int = 0
    interrupted_waits: int = 0
    splits: int = 0
    failures: Dict[str, str] = field(default_factory=dict)


class RepoFetcher:
    """1 リポジトリの取得。外部への問い合わせは git_ops を通す（テストでは差し替える）"""

    def __init__(self, spec: C.RepoSpec, git_dir: Path, ledger: Ledger, pacer: Pacer,
                 creds: Optional[git_ops.Credentials] = None, settings: Optional[Settings] = None,
                 ops=git_ops):
        self.spec = spec
        self.repo = spec.key
        self.git_dir = Path(git_dir)
        self.ledger = ledger
        self.pacer = pacer
        self.creds = creds
        self.s = settings or Settings()
        self.ops = ops
        self.stats = FetchStats()

    # ---- 待ちと取り直し（§3.4）----
    def _log(self, kind: str, batch: str, n_refs: int, res: Optional[GitResult], result: str,
             error_kind: str = "", note: str = "") -> None:
        self.ledger.log_fetch(host=self.spec.host, repo=self.repo, kind=kind, batch=batch, n_refs=n_refs,
                              result=result, http_status=(res.http_status or "") if res else "",
                              error_kind=error_kind, seconds=round(res.seconds, 1) if res else "",
                              note=note)

    def wait_for_connection(self) -> bool:
        """軽い問い合わせを送り続け、相手が答えたら True。connection_wait_max 待っても戻らなければ False"""
        clock, sleep = self.pacer.clock, self.pacer.sleep
        start = clock()
        last_note = start
        self.stats.connection_waits += 1
        logger.error(f"[{self.repo}] 通信できません。先へ進まずに、通信が戻るまで待ちます")
        while clock() - start < self.s.connection_wait_max:
            sleep(self.s.probe_interval)
            res = self.pacer.call(lambda: self.ops.ls_remote(self.spec.url, self.creds, "HEAD",
                                                             self.s.ls_remote_timeout))
            if res.ok or classify(res) != CONNECTION:
                logger.warning(f"[{self.repo}] 通信が戻りました（{(clock() - start) / 60:.0f} 分待ちました）")
                self._log("probe", "", 0, res, "back")
                return True
            now = clock()
            if now - last_note >= self.s.wait_note_interval:
                logger.warning(f"[{self.repo}] 通信が戻るのを待っています（{(now - start) / 60:.0f} 分経過。"
                               f"最大 {self.s.connection_wait_max / 3600:.0f} 時間）")
                last_note = now
        logger.error(f"[{self.repo}] {self.s.connection_wait_max / 3600:.0f} 時間待っても通信が戻りません。"
                     f"記録して次へ進みます")
        return False

    def request(self, kind: str, batch: str, n_refs: int, fn: Callable[[], GitResult]) -> Outcome:
        """1 回の問い合わせを、混んでいるとき・通信できないときの待ちと取り直しを含めて行う"""
        rate_tries = 0
        intr_tries = 0
        recoveries = 0
        while True:
            res = self.pacer.call(fn)
            if kind == "fetch":
                self.stats.fetch_calls += 1
            if res.ok:
                self._log(kind, batch, n_refs, res, "ok")
                return Outcome(res, True)
            ek = classify(res)
            self._log(kind, batch, n_refs, res, "fail", ek, res.tail())
            if ek == RATE_LIMIT and rate_tries < self.s.rate_limit_retries:
                rate_tries += 1
                self.stats.rate_limit_waits += 1
                logger.warning(f"[{self.repo}] {kind} {batch} が混んでいます（HTTP {res.http_status}）。"
                               f"{self.s.rate_limit_wait / 60:.0f} 分待って取り直します（{rate_tries}/{self.s.rate_limit_retries}）")
                self.pacer.sleep(self.s.rate_limit_wait)
                continue
            if ek == INTERRUPTED and intr_tries < self.s.interrupted_retries:
                intr_tries += 1
                self.stats.interrupted_waits += 1
                logger.warning(f"[{self.repo}] {kind} {batch} が転送の途中で切れました。"
                               f"{self.s.interrupted_wait / 60:.0f} 分待って取り直します（{intr_tries}/{self.s.interrupted_retries}）")
                self.pacer.sleep(self.s.interrupted_wait)
                continue
            if ek == CONNECTION:
                if recoveries >= self.s.connection_recovery_retries:
                    return Outcome(res, False, ek, reason=f"通信のことで失敗し続けた（{recoveries} 回取り直した）: {res.tail()}")
                if not self.wait_for_connection():
                    return Outcome(res, False, ek, reason=f"通信が戻らない（{self.s.connection_wait_max / 3600:.0f} 時間待った）: {res.tail()}")
                recoveries += 1
                logger.warning(f"[{self.repo}] {kind} {batch} を取り直します"
                               f"（通信が戻った後の取り直し {recoveries}/{self.s.connection_recovery_retries}）")
                continue
            # そのほか（混んでいる・途中で切れたのが続いた場合を含む）
            return Outcome(res, False, ek, split=True, reason=res.tail())

    # ---- 取得（§3.3）----
    def _fetch_once(self, refs: Sequence[str], batch: str) -> Outcome:
        return self.request("fetch", batch, len(refs),
                            lambda: self.ops.fetch_refs(self.git_dir, self.spec.url, refs, self.creds,
                                                        self.s.fetch_timeout))

    def fetch_split(self, refs: Sequence[str], batch: str) -> Dict[str, str]:
        """refs を取る。「そのほか」の失敗なら半分に割って取り直す。取れなかった ref → 理由 を返す"""
        out = self._fetch_once(refs, batch)
        if out.ok:
            return {}
        if not out.split:
            return {r: out.reason for r in refs}
        # 途中まで手元に入った ref は外す（fetch は普通は全部か無しだが、念のため）
        present = self.ops.existing_objects(self.git_dir, refs)
        remaining = [r for r in refs if r not in present]
        if not remaining:
            return {}
        if len(remaining) == 1:
            return {remaining[0]: out.reason}
        self.stats.splits += 1
        mid = len(remaining) // 2
        logger.warning(f"[{self.repo}] {batch}（{len(remaining)} 本）が失敗 → {mid} 本と {len(remaining) - mid} 本に割って取り直します: "
                       f"{out.reason[-150:]}")
        fails = self.fetch_split(remaining[:mid], f"{batch}a")
        fails.update(self.fetch_split(remaining[mid:], f"{batch}b"))
        return fails

    def tidy(self, batch: str) -> None:
        """軽い整理（§3.3）。空きが足りなければ飛ばして記録する。外部へのアクセスはない"""
        free = self.ops.free_bytes(self.git_dir)
        if free < self.s.min_free_gb * GB:
            self.stats.tidy_skipped += 1
            self._log("tidy", batch, 0, None, "skipped", note=f"空き {free / GB:.1f} GB < {self.s.min_free_gb} GB")
            logger.warning(f"[{self.repo}] 空きが少ないので整理を飛ばします（{free / GB:.1f} GB）")
            return
        r1 = self.ops.pack_refs(self.git_dir)
        need = self.ops.objects_pack_size(self.git_dir)
        if free - need < self.s.min_free_gb * GB:
            self.stats.tidy_skipped += 1
            self._log("tidy", batch, 0, r1, "pack_refs_only" if r1.ok else "fail",
                      note=f"repack は飛ばした（空き {free / GB:.1f} GB・中身 {need / GB:.1f} GB）")
            return
        r2 = self.ops.repack_geometric(self.git_dir)
        self.stats.tidies += 1
        ok = r1.ok and r2.ok
        self._log("tidy", batch, 0, r2, "ok" if ok else "fail",
                  note="" if ok else f"pack-refs: {r1.tail(150)} / repack: {r2.tail(150)}")

    def run(self, refs: Sequence[str]) -> Dict[str, str]:
        """全部の ref を取る（1 周 → 取り直し）。最後まで取れなかった ref → 理由 を返し、fetch_failures.csv にも残す"""
        refs = list(refs)
        n = (len(refs) + self.s.batch_refs - 1) // self.s.batch_refs
        fails: Dict[str, str] = {}
        logger.info(f"[{self.repo}] {len(refs)} 本を {n} かたまりで取ります")
        for i in range(n):
            part = refs[i * self.s.batch_refs:(i + 1) * self.s.batch_refs]
            f = self.fetch_split(part, f"{i + 1}/{n}")
            self.stats.batches += 1
            if f:
                self.ledger.log_failures(self.repo, f)
                fails.update(f)
            if (i + 1) % self.s.tidy_every_batches == 0 and i + 1 < n:
                self.tidy(f"{i + 1}/{n}")
            if (i + 1) % 50 == 0:
                logger.info(f"[{self.repo}] {i + 1}/{n} かたまり（失敗 {len(fails)} 本）")
        for rnd in range(1, self.s.final_retries + 1):
            if not fails:
                break
            logger.warning(f"[{self.repo}] 取れなかった {len(fails)} 本を、{self.s.final_retry_wait / 60:.0f} 分空けて取り直します"
                           f"（{rnd}/{self.s.final_retries}）")
            self.pacer.sleep(self.s.final_retry_wait)
            retry = sorted(fails)
            fails = {}
            m = (len(retry) + self.s.retry_batch_refs - 1) // self.s.retry_batch_refs
            for j in range(m):
                part = retry[j * self.s.retry_batch_refs:(j + 1) * self.s.retry_batch_refs]
                f = self.fetch_split(part, f"retry{rnd}-{j + 1}/{m}")
                if f:
                    self.ledger.log_failures(self.repo, f)
                    fails.update(f)
        if n:
            self.tidy("end")
        self.stats.failures = fails
        return fails
