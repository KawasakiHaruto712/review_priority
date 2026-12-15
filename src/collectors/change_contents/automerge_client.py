"""Gerrit の REST の Get Diff を 1 ファイルずつ取る（design.md §9.3・§9.6）

- parent も base も付けない（マージの版では Auto Merge と比べた差分になる）。whitespace=IGNORE_NONE を明示する。
- 取得先ごとに、1 回の問い合わせが終わってから delay 秒空けて次を送る（Pacer。既定 1 秒、Wikimedia 8 秒）。
- ログインのヘッダの値は、引数・ログ・記録に出さない（git_ops.Credentials で伏せる）。本人のメールアドレスは送らない。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional
from urllib.parse import quote

import requests

from src.collectors.change_contents import config as C
from src.collectors.change_contents.fetcher import Pacer   # 1 回の問い合わせが終わってから gap 秒空ける（git の取得と同じもの）
from src.collectors.change_contents.git_ops import Credentials

logger = logging.getLogger(__name__)

# 失敗の種類（§9.6）
OK = "ok"
CONNECTION = "connection"   # 通信できない：先へ進まずに待つ
RATE_LIMIT = "rate_limit"   # 混んでいる（429・503）：5 分待って同じファイルを取り直す
NOT_FOUND = "not_found"     # 404：記録して次へ
OTHER = "other"             # そのほか（時間切れ・5xx・答えが読めない）：記録して次へ、最後に取り直す

XSSI_PREFIX = ")]}'"


@dataclass
class DiffResult:
    kind: str
    status: Optional[int]
    seconds: float
    diff: Optional[Dict[str, Any]] = None
    error: str = ""


def _is_connection_error(e: BaseException) -> bool:
    """requests の ConnectionError（接続の時間切れを含む）か。包み直された例外の原因もたどる（change_collector.py と同じ）"""
    seen = set()
    while e is not None and id(e) not in seen:
        if isinstance(e, requests.exceptions.ConnectionError):
            return True
        seen.add(id(e))
        e = e.__cause__ or e.__context__
    return False


def parse_body(text: str) -> Dict[str, Any]:
    """Gerrit の答え（先頭に )]}' が付く）を JSON として読む"""
    t = text.lstrip()
    if t.startswith(XSSI_PREFIX):
        t = t[len(XSSI_PREFIX):]
    return json.loads(t)


def project_change_id(project: str, change: int) -> str:
    """<プロジェクト>~<Change の番号>（プロジェクトの / は %2F にする）"""
    return f"{quote(project, safe='')}~{change}"


def diff_url(host: str, project: str, change: int, ps: int, path: str) -> str:
    """版は SHA ではなく版の番号で指す（2026-12-08 改めた）。

    同じコミットが 1 つの Change の 2 つの版にあると、SHA で指したときに Gerrit が
    「Multiple patch sets for "<SHA>": <Change>,4; <Change>,5」と 404 を返すため（本番の qtbase で見つかった）。
    Gerrit の REST の revision-id は版の番号でもよい。
    """
    return (f"{host.rstrip('/')}/changes/{project_change_id(project, change)}/revisions/{int(ps)}"
            f"/files/{quote(path, safe='')}/diff?whitespace=IGNORE_NONE")


class DiffClient:
    """1 つの取得先（ホスト）への問い合わせ。session はテストで差し替えられる"""

    def __init__(self, host: str, project: str, pacer: Pacer, creds: Optional[Credentials] = None,
                 session: Optional[requests.Session] = None):
        self.host = host.rstrip("/")
        self.project = project
        self.pacer = pacer
        self.creds = creds
        self.session = session or requests.Session()
        headers = {"Accept": "application/json", "User-Agent": C.AM_USER_AGENT}
        if creds is not None:
            name, _, value = creds.header().partition(": ")
            headers[name] = value
        self.session.headers.update(headers)

    def _redact(self, text: str) -> str:
        return self.creds.redact(text) if (self.creds and text) else (text or "")

    def get_diff(self, change: int, ps: int, path: str) -> DiffResult:
        url = diff_url(self.host, self.project, change, ps, path)
        t0 = [0.0]   # 応答の時間だけを測る（間隔の待ちは含めない。2026-12-08 の試しの後に直した）

        def call():
            t0[0] = time.monotonic()
            return self.session.get(url, timeout=(C.AM_CONNECT_TIMEOUT_SEC, C.AM_READ_TIMEOUT_SEC))

        try:
            resp = self.pacer.call(call)
        except requests.exceptions.RequestException as e:
            sec = time.monotonic() - t0[0]
            kind = CONNECTION if _is_connection_error(e) else OTHER
            return DiffResult(kind, None, sec, error=self._redact(f"{type(e).__name__}: {e}")[-300:])
        sec = time.monotonic() - t0[0]
        st = resp.status_code
        if st == 200:
            try:
                return DiffResult(OK, st, sec, diff=parse_body(resp.text))
            except ValueError as e:
                return DiffResult(OTHER, st, sec, error=f"答えが読めない: {e}"[:300])
        body = self._redact((resp.text or "").strip().replace("\n", " "))[:200]
        if st in (429, 503):
            return DiffResult(RATE_LIMIT, st, sec, error=f"HTTP {st} {body}")
        if st == 404:
            return DiffResult(NOT_FOUND, st, sec, error=f"HTTP 404 {body}")
        return DiffResult(OTHER, st, sec, error=f"HTTP {st} {body}")

    def probe(self) -> bool:
        """通信が戻ったか（5xx 以外の答えが返れば戻った。投げ直しの仕組みは通さない）"""
        try:
            resp = self.pacer.call(lambda: self.session.get(self.host + C.AM_PROBE_PATH,
                                                            timeout=(C.AM_CONNECT_TIMEOUT_SEC, 60)))
            return resp.status_code < 500
        except requests.exceptions.RequestException:
            return False
