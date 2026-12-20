"""1 つの版の 12 個を計算する（design.md §13.9.3・決まり①〜④）。

材料は、変更前の木と今の版の木の差（gitdiff.FilePair の並び）と、ファイルごとの Lizard の結果。
- 塊（T18〜T20）：変えたファイル全部（テキストなら言語を問わない。バイナリは塊 0）の塊を、追加だけ・削除だけ・両方に分けて数える。
- 平均・最大：変えたファイルのうち、今の版で Lizard で読めるもの（削除したものは入らない）の値。0 個なら 0（①②）。
- 変更前との差：変えたファイルごとの（今の値 − 変更前の値）の合計。符号つき（③）。読めない側・無い側は 0
  （足したファイルは今の値、削除したファイルは −変更前の値）。
- メソッド：名前＋引数で同じかを決め、重ならないように数える（④）。追加＝今にあって変更前に無い、削除＝その逆、
  変更＝両方にあり、変更前の範囲に削除の行がかかるか、今の範囲に追加の行がかかる。名前・引数を変えたら削除＋追加。
"""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from typing import Callable

from src.analysis.preliminary_analysis.pretrained_encoders.features.code import constants as C
from src.analysis.preliminary_analysis.pretrained_encoders.features.code.gitdiff import FilePair
from src.analysis.preliminary_analysis.pretrained_encoders.features.code.lizard_metrics import FileMetrics

# (中身の SHA, ファイル名, モード) → Lizard の結果（読まないファイルは None）
MetricsOf = Callable[[str, str, str], "FileMetrics | None"]


@dataclass
class VersionResult:
    values: dict[str, float]
    stats: dict[str, int]


def _touches(ranges: list[tuple[int, int]], sorted_lines: list[int]) -> bool:
    """どれかの範囲 [始まり, 終わり] に、行が 1 つでもかかるか。"""
    for start, end in ranges:
        k = bisect_left(sorted_lines, start)
        if k < len(sorted_lines) and sorted_lines[k] <= end:
            return True
    return False


def compute(pairs: list[FilePair], metrics_of: MetricsOf) -> VersionResult:
    hunks = {n: 0 for n in C.HUNK_FEATURES}
    now_ccn: list[int] = []
    now_nd: list[int] = []
    delta_ccn = delta_nd = 0
    added = deleted = modified = 0
    stats = {n: 0 for n in C.STAT_COLUMNS}
    stats["files_in_diff"] = len(pairs)
    for p in pairs:
        hunks["hunks_added_only"] += p.hunks_added_only
        hunks["hunks_deleted_only"] += p.hunks_deleted_only
        hunks["hunks_mixed"] += p.hunks_mixed
        now = metrics_of(p.new_sha, p.new_path, p.new_mode) if p.has_new else None
        before = metrics_of(p.old_sha, p.old_path, p.old_mode) if p.has_old else None
        if now is None and before is None:
            continue
        if now is not None:
            now_ccn.append(now.ccn)
            now_nd.append(now.nd)
            stats["lizard_files_now"] += 1
        if before is not None:
            stats["lizard_files_before"] += 1
        delta_ccn += (now.ccn if now else 0) - (before.ccn if before else 0)
        delta_nd += (now.nd if now else 0) - (before.nd if before else 0)
        if (now is not None and now.recursion) or (before is not None and before.recursion):
            stats["recursion_files"] += 1
        if (now is not None and now.has_duplicate_methods) or (before is not None and before.has_duplicate_methods):
            stats["duplicate_method_files"] += 1
        new_m = now.methods if now is not None else {}
        old_m = before.methods if before is not None else {}
        added += sum(1 for k in new_m if k not in old_m)
        deleted += sum(1 for k in old_m if k not in new_m)
        if new_m and old_m:
            dels = sorted(p.deleted_lines)
            adds = sorted(p.added_lines)
            for k in new_m.keys() & old_m.keys():
                if _touches(old_m[k], dels) or _touches(new_m[k], adds):
                    modified += 1
    values = {
        **{k: float(v) for k, v in hunks.items()},
        "complexity_mean": (sum(now_ccn) / len(now_ccn)) if now_ccn else 0.0,
        "complexity_max": float(max(now_ccn)) if now_ccn else 0.0,
        "complexity_delta": float(delta_ccn),
        "nesting_depth_mean": (sum(now_nd) / len(now_nd)) if now_nd else 0.0,
        "nesting_depth_max": float(max(now_nd)) if now_nd else 0.0,
        "nesting_depth_delta": float(delta_nd),
        "methods_added": float(added),
        "methods_deleted": float(deleted),
        "methods_modified": float(modified),
    }
    return VersionResult(values=values, stats=stats)
