"""版ごとの表を読み、レコードの時点 t の最新の版の 12 個を引く（design.md §13.9.1・§13.9.4）。

- 値は t までに作られた版のうち最新のもの（ChangeFacts.latest_revision と同じ）から引く。
- 中身の取れない版（状態が ok でない）が最新なら None を返す。その日のその Change のレコードは使わない（§13.9.4 の最後）。
- 表に無い版は止める（計算が終わっていない・版の一覧と違う。黙って抜かさない）。
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from src.analysis.preliminary_analysis.pretrained_encoders.features.code import constants as C
from src.analysis.preliminary_analysis.pretrained_encoders.features.code.build import read_shard, shard_path
from src.analysis.preliminary_analysis.pretrained_encoders.features.extra.common import ChangeFacts


class CodeTableIncomplete(RuntimeError):
    """表に無い版を引いた。"""


class CodeFeatureIndex:
    def __init__(self, values: dict[tuple[int, int], tuple[float, ...] | None], repo: str = ""):
        self.repo = repo
        self._values = values

    @classmethod
    def load(cls, repo: str, root: Path = C.OUTPUT_ROOT) -> "CodeFeatureIndex":
        """全部の分（下 2 桁 100 個）が書き終わっていなければ止める。"""
        out_dir = Path(root) / repo
        missing = [s for s in range(C.SHARDS) if not shard_path(out_dir, s).exists()]
        if missing:
            raise CodeTableIncomplete(f"[{repo}] コードの特徴量の表が {len(missing)} 分足りません"
                                      f"（例：下 2 桁 {missing[:5]}）。先に計算してください")
        values: dict[tuple[int, int], tuple[float, ...] | None] = {}
        errors = []
        for s in range(C.SHARDS):
            for r in read_shard(shard_path(out_dir, s)):
                key = (int(r["change"]), int(r["ps"]))
                if r["status"] == C.STATUS_OK:
                    values[key] = tuple(float(r[k]) for k in C.CODE_FEATURES)
                elif r["status"] == C.STATUS_UNAVAILABLE:
                    values[key] = None
                else:                                   # 計算の失敗は「取れない」と区別し、黙って外さない
                    errors.append(key)
        if errors:
            raise CodeTableIncomplete(f"[{repo}] 計算に失敗した版が {len(errors)} あります（例：{errors[:5]}）。"
                                      f"直してから --redo-unavailable で計算し直してください")
        return cls(values, repo)

    def __len__(self) -> int:
        return len(self._values)

    def version_values(self, change: int, ps: int) -> dict[str, float] | None:
        key = (int(change), int(ps))
        if key not in self._values:
            raise CodeTableIncomplete(f"[{self.repo}] Change {change} の版 {ps} がコードの特徴量の表にありません")
        v = self._values[key]
        return None if v is None else dict(zip(C.CODE_FEATURES, v))

    def features(self, facts: ChangeFacts, t: datetime) -> dict[str, float] | None:
        """t の最新の版の 12 個。中身の取れない版なら None（レコードを使わない）。"""
        rev = facts.latest_revision(t)
        if rev is None:
            raise ValueError(f"Change {facts.number} は t={t} に版がありません（§12.4 では起きないはず）")
        return self.version_values(facts.number, rev.number)
