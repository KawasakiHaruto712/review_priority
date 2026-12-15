"""記録のファイルの書き出しと、再開のときの読み込み（design.md §3.4・§3.6・§5.1）

- fetch_log.csv      かたまりごと（と軽い整理）の記録。追記する
- fetch_failures.csv 取れなかった ref と理由。追記し、ref ごとに最後の理由を使う（missing.csv の理由に使う）
- ls_remote_<repo>.tsv  実行の最初に取った Gerrit の版の ref の一覧（SHA \\t ref）
- missing.csv        §4 の確かめの結果、取れなかった版（理由つき）。確かめのたびに対象のリポジトリの行を書き直す
- summary.json       リポジトリごとの件数。リポジトリごとに上書きでまとめる
- <repo>.lock        同じリポジトリを 2 つのプロセスで同時に取らないための印

**記録には出力先からの相対パスだけを書き、絶対パスを書かない**（別の機械へ移せるように。§5.1）。
"""

from __future__ import annotations

import csv
import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from src.collectors.change_contents.config import LOCK_SUFFIX

FETCH_LOG_FIELDS = ["time", "host", "repo", "kind", "batch", "n_refs", "result", "http_status",
                    "error_kind", "seconds", "note"]
FAILURE_FIELDS = ["time", "repo", "ref", "reason"]
MISSING_FIELDS = ["repo", "change", "ps", "ref", "reason"]


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


class LockHeld(RuntimeError):
    """印のファイルが既にある（別のプロセスが取っている、または前の実行が途中で落ちた）"""


class Ledger:
    def __init__(self, out: Path):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    # ---- 追記の CSV ----
    def _append(self, name: str, fields: List[str], rows: Iterable[Dict[str, Any]]) -> None:
        path = self.out / name
        with self._lock:
            new = not path.exists() or path.stat().st_size == 0
            with open(path, "a", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                if new:
                    w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k, "") for k in fields})

    def append_csv(self, name: str, fields: List[str], rows: Iterable[Dict[str, Any]]) -> None:
        """追記の CSV（2026-12-08 追加。Auto Merge の記録 §9.7 に使う）"""
        self._append(name, fields, rows)

    def read_csv(self, name: str) -> List[Dict[str, str]]:
        path = self.out / name
        if not path.exists():
            return []
        with open(path, encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))

    def rewrite_csv_for_repo(self, name: str, fields: List[str], repo: str, rows: List[Dict[str, Any]]) -> None:
        """対象のリポジトリの行だけを書き直す（missing.csv と同じやり方。2026-12-08 追加）"""
        path = self.out / name
        with self._lock:
            kept: List[Dict[str, Any]] = []
            if path.exists():
                with open(path, encoding="utf-8", newline="") as fh:
                    kept = [r for r in csv.DictReader(fh) if r["repo"] != repo]
            tmp = Path(str(path) + ".tmp")
            with open(tmp, "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader()
                for r in kept + rows:
                    w.writerow({k: r.get(k, "") for k in fields})
            os.replace(tmp, path)

    def log_fetch(self, **row: Any) -> None:
        row.setdefault("time", now_str())
        self._append("fetch_log.csv", FETCH_LOG_FIELDS, [row])

    def log_failures(self, repo: str, failures: Dict[str, str]) -> None:
        t = now_str()
        self._append("fetch_failures.csv", FAILURE_FIELDS,
                     [{"time": t, "repo": repo, "ref": ref, "reason": reason} for ref, reason in failures.items()])

    def last_failures(self, repo: str) -> Dict[str, str]:
        """ref ごとの最後の失敗の理由（再開・確かめのときに読む）"""
        path = self.out / "fetch_failures.csv"
        out: Dict[str, str] = {}
        if not path.exists():
            return out
        with open(path, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r["repo"] == repo:
                    out[r["ref"]] = r["reason"]
        return out

    # ---- ls-remote の一覧 ----
    def write_ls_remote(self, repo: str, refs: Dict[str, str]) -> None:
        path = self.out / f"ls_remote_{repo}.tsv"
        tmp = Path(str(path) + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            for ref in sorted(refs):
                fh.write(f"{refs[ref]}\t{ref}\n")
        os.replace(tmp, path)

    def read_ls_remote(self, repo: str) -> Optional[Dict[str, str]]:
        path = self.out / f"ls_remote_{repo}.tsv"
        if not path.exists():
            return None
        out = {}
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                p = line.rstrip("\n").split("\t")
                if len(p) == 2:
                    out[p[1]] = p[0]
        return out

    # ---- missing.csv（リポジトリごとに書き直す）----
    def write_missing(self, repo: str, rows: List[Dict[str, Any]]) -> None:
        path = self.out / "missing.csv"
        with self._lock:
            kept: List[Dict[str, Any]] = []
            if path.exists():
                with open(path, encoding="utf-8", newline="") as fh:
                    kept = [r for r in csv.DictReader(fh) if r["repo"] != repo]
            tmp = Path(str(path) + ".tmp")
            with open(tmp, "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=MISSING_FIELDS)
                w.writeheader()
                for r in kept + rows:
                    w.writerow({k: r.get(k, "") for k in MISSING_FIELDS})
            os.replace(tmp, path)

    # ---- summary.json（リポジトリごとにまとめる）----
    def update_summary(self, repo: str, **values: Any) -> None:
        path = self.out / "summary.json"
        with self._lock:
            data: Dict[str, Any] = {}
            if path.exists():
                with open(path, encoding="utf-8") as fh:
                    data = json.load(fh)
            entry = data.setdefault(repo, {})
            entry.update(values)
            entry["updated_at"] = now_str()
            tmp = Path(str(path) + ".tmp")
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, ensure_ascii=False, indent=1)
            os.replace(tmp, path)

    def read_summary(self) -> Dict[str, Any]:
        path = self.out / "summary.json"
        if not path.exists():
            return {}
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    # ---- 印のファイル（§3.6）----
    def acquire(self, repo: str) -> Path:
        path = self.out / f"{repo}{LOCK_SUFFIX}"
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise LockHeld(f"{repo}{LOCK_SUFFIX} があります。別のプロセスが取っているか、前の実行が途中で落ちました。"
                           f"動いていないことを確かめてから消してください")
        with os.fdopen(fd, "w") as fh:
            fh.write(f"pid={os.getpid()} started={now_str()}\n")
        return path

    def release(self, repo: str) -> None:
        path = self.out / f"{repo}{LOCK_SUFFIX}"
        try:
            path.unlink()
        except FileNotFoundError:
            pass
