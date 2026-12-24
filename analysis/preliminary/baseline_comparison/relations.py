"""GPP のグラフの線を作るための、Change どうしの関係（design.md §9.4）。

Change の記録（収集した JSON）から、作者・版ごとの変更ファイル・人のレビュアーを、時刻つきで取り出す。
その日の線には、**その日の 0 時より前の記録だけ**を使う：
- ファイル：0 時より前に作られた最後の版の変更ファイル（日の途中で作られた Change には、まだない）
- レビュアー：0 時より前に人のレビューのコメントを付けた人（ボット・自動の記録・作者本人は除く。ラベルと同じ決まり）
- 作者：作られた時に決まるので、そのまま使う

線の種類は元の論文と同じ 4 つ（同じファイル・同じ作者・同じレビュアー・よく組む作者とレビュアーの組）。
同じ 2 つの Change が複数の種類でつながれば、線も複数になる（元の公開コードと同じ）。
"""
from __future__ import annotations

import bisect
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import sparse

from src.common.bot_detection import BotDetector, host_of, is_human_review_message
from src.common.data_loader import DEFAULT_CHANGES_DIR_TEMPLATE
from src.common.time_utils import parse_dt
from src.features.extra.common import MAGIC_FILES, _account_id

logger = logging.getLogger(__name__)


def _dt(value) -> datetime | None:
    """parse_dt と同じ値を速く返す（"YYYY-MM-DD HH:MM:SS.nnnnnnnnn"。ナノ秒は切り捨て）。"""
    try:
        d = datetime.fromisoformat(value[:26])
        return d if d.tzinfo is None else parse_dt(value)
    except (TypeError, ValueError):
        return parse_dt(value)


@dataclass
class ChangeRelation:
    created: datetime
    owner: object
    rev_times: list[datetime] = field(default_factory=list)          # 昇順
    rev_files: list[np.ndarray] = field(default_factory=list)        # rev_times と同じ並び。ファイルの番号
    reviewers: list[tuple[datetime, object]] = field(default_factory=list)   # (最初のレビューの時刻, 人)。時刻の昇順

    def files_before(self, t: datetime) -> np.ndarray:
        i = bisect.bisect_left(self.rev_times, t)
        return self.rev_files[i - 1] if i else np.empty(0, dtype=np.int32)

    def reviewers_before(self, t: datetime) -> list:
        return [r for d, r in self.reviewers if d < t]


class Relations:
    """1 つのリポジトリの Change どうしの関係。"""

    def __init__(self, changes, detector: BotDetector):
        """changes：Change の JSON（dict）を 1 件ずつ返すもの（全部をメモリに溜めない）。"""
        self.by_id: dict[int, ChangeRelation] = {}
        self._file_ids: dict[str, int] = {}
        for c in changes:
            rel = self._read(c, detector)
            if rel is not None:
                self.by_id[int(c.get("change_number") or c.get("_number"))] = rel
        # 作者とレビュアーの組 → その組になった Change ごとの、最初のレビューの時刻（昇順）
        pairs: dict[tuple, list[datetime]] = defaultdict(list)
        for rel in self.by_id.values():
            for d, r in rel.reviewers:
                pairs[(rel.owner, r)].append(d)
        self.pairs = {k: sorted(v) for k, v in pairs.items()}
        self._pair_ids = {k: i for i, k in enumerate(self.pairs)}
        self._created = sorted(r.created for r in self.by_id.values())

    def _read(self, c: dict, detector: BotDetector) -> ChangeRelation | None:
        created = _dt(c.get("created"))
        if created is None:
            return None
        rel = ChangeRelation(created=created, owner=_account_id(c.get("owner") or {}))
        revs = []
        for rev in (c.get("revisions") or {}).values():
            t = _dt(rev.get("created")) if isinstance(rev, dict) else None
            if t is None:
                continue
            ids = [self._file_ids.setdefault(p, len(self._file_ids)) for p in (rev.get("files") or {}) if p not in MAGIC_FILES]
            revs.append((t, int(rev.get("_number") or 0), np.array(ids, dtype=np.int32)))
        revs.sort(key=lambda x: (x[0], x[1]))
        rel.rev_times, rel.rev_files = [r[0] for r in revs], [r[2] for r in revs]
        first: dict[object, datetime] = {}
        for m in c.get("messages") or []:
            if isinstance(m, dict) and is_human_review_message(m, c, detector):
                d, who = _dt(m.get("date")), _account_id(m.get("author") or {})
                if d is not None and who is not None and (who not in first or d < first[who]):
                    first[who] = d
        rel.reviewers = sorted(((d, r) for r, d in first.items()), key=lambda x: (x[0], str(x[1])))
        return rel

    # ── 学習の区間だけで決める値 ─────────────────────────────
    def pair_threshold(self, end: datetime) -> float:
        """「よく組む」のしきい値 T：end までの、組ごとの Change の数の平均（0 件の組は数えない）。"""
        n = [k for k in (bisect.bisect_right(v, end) for v in self.pairs.values()) if k]
        return float(np.mean(n)) if n else 0.0

    def submitted_per_day(self, end: datetime) -> float:
        """データの始まりの日 〜 end の、1 日に提出された Change の数の平均。"""
        n = bisect.bisect_right(self._created, end)
        if n == 0:
            return 0.0
        days = (end.date() - self._created[0].date()).days + 1
        return n / days

    # ── その日の線 ────────────────────────────────────
    def edges(self, ids, day: datetime, threshold: float) -> np.ndarray:
        """その日の Change（ids の並び）をつなぐ線 [2, 線の数]。1 行目が作られたのが古いほう、2 行目が新しいほう。

        番号は ids の中の位置（特徴量の行と同じ並び）。使う記録は day（その日の 0 時）より前だけ。
        """
        missing = [int(i) for i in ids if int(i) not in self.by_id]
        if missing:
            raise KeyError(f"{day.date()}：Change の記録がありません（{len(missing)} 件：{missing[:5]}）")
        rels = [self.by_id[int(i)] for i in ids]
        order = sorted(range(len(rels)), key=lambda i: (rels[i].created, int(ids[i])))      # 古い順
        files, owners, reviewers, pairs = [], [], [], []
        for i in order:
            r = rels[i]
            who = r.reviewers_before(day)
            files.append(r.files_before(day))
            owners.append([] if r.owner is None else [r.owner])
            reviewers.append(who)
            pairs.append([self._pair_ids[(r.owner, w)] for w in who
                          if bisect.bisect_left(self.pairs[(r.owner, w)], day) > threshold])
        parts = [_joined(files, False), _joined(_number(owners), False), _joined(_number(reviewers), False),
                 _joined(pairs, True)]
        e = np.concatenate(parts, axis=1)
        return np.asarray(order, dtype=np.int32)[e]


def _number(lists: list[list]) -> list[list[int]]:
    ids: dict = {}
    return [[ids.setdefault(x, len(ids)) for x in xs] for xs in lists]


def _joined(items: list, count: bool) -> np.ndarray:
    """共通の要素を持つ 2 つの行の番号の組（前の行, 後ろの行）。count なら、共通の要素の数だけ線を重ねる。"""
    n = len(items)
    sizes = [len(x) for x in items]
    if sum(sizes) == 0:
        return np.empty((2, 0), dtype=np.int64)
    rows = np.repeat(np.arange(n), sizes)
    cols = np.unique(np.concatenate([np.asarray(x, dtype=np.int64) for x in items if len(x)]), return_inverse=True)[1]
    m = sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, cols)), shape=(n, int(cols.max()) + 1))
    p = sparse.triu(m @ m.T, k=1).tocoo()
    pair = np.stack([p.row, p.col]).astype(np.int64)
    pair = np.repeat(pair, p.data, axis=1) if count else pair
    return pair[:, np.lexsort((pair[1], pair[0]))]


def iter_changes(project: str, changes_dir: Path | None = None):
    """Change の JSON を 1 件ずつ返す（読む範囲と順は data_loader.load_changes と同じ。全部をメモリに溜めない）。"""
    d = Path(changes_dir or str(DEFAULT_CHANGES_DIR_TEMPLATE).format(project=project))
    paths = sorted(d.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"[{project}] Change の JSON がありません：{d}")
    for p in paths:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            logger.warning(f"読み込み失敗のためスキップ: {p} ({e})")
            continue
        yield from (x for x in (data if isinstance(data, list) else [data]) if isinstance(x, dict))


def load_relations(project: str) -> Relations:
    rel = Relations(iter_changes(project), BotDetector(host_of(project)))
    logger.info(f"[{project}] Change の関係：{len(rel.by_id):,} 件・作者とレビュアーの組 {len(rel.pairs):,}")
    return rel


def day_start(day: datetime) -> datetime:
    """その日の 0 時。"""
    return datetime(day.year, day.month, day.day)
