"""feature_table の設定値（design.md）。"""
from src.analysis.preliminary_analysis.pretrained_encoders.features.code.constants import CODE_FEATURES
from src.analysis.preliminary_analysis.pretrained_encoders.features.extra.status import STATUS_FEATURES
from src.analysis.preliminary_analysis.pretrained_encoders.features.extra.ticket import TICKET_FEATURES
from src.analysis.preliminary_analysis.pretrained_encoders.features.extra.waiting import WAITING_FEATURES
from src.analysis.preliminary_analysis.pretrained_encoders.features.feature_builder import FEATURE_NAMES
from src.config.path import DEFAULT_DATA_DIR

# ── 置き場所（§1） ─────────────────────────────────────
OUTPUT_ROOT = DEFAULT_DATA_DIR / "analysis" / "preliminary_analysis" / "feature_table"
TABLE_ROOT = OUTPUT_ROOT / "table"            # 表：<TABLE_ROOT>/<project>/pretrain.npz と pretrain_meta.json
SELECTION_ROOT = OUTPUT_ROOT / "selection"    # 相関の結果

# ── 表の列（§2.2） ────────────────────────────────────
# 並びは既存の 15 個 → チケット自身 13 → 開発状況 22 → 待っている間 17 → コードの情報 12（絞る前の 79 個。
# コードの 12 個は 2026-12-16 追加。§2.2・pretrained_encoders/design.md §13.9）
ALL_FEATURE_NAMES: list[str] = (list(FEATURE_NAMES) + list(TICKET_FEATURES) + list(STATUS_FEATURES) + list(WAITING_FEATURES)
                                + list(CODE_FEATURES))
# 代わりの値（pretrained_encoders/design.md §13.2）を入れうる 20 個。印（filled）の列の並び
_FILLABLE = {
    "merge_rate", "recent_merge_rate", "days_to_feature_release",
    "merge_ratio_60d", "merge_ratio_total", "ci_last_result", "ci_fail_ratio",
    "prior_reviewer_count", "prior_message_count", "ci_run_count", "recheck_count", "author_open_changes",
    "file_days_since_change", "avg_days_between_revisions", "days_since_last_ci",
    "avg_days_to_merge", "avg_days_to_close", "core_first_response_days", "prior_first_response_days",
    "non_core_change_ratio",
}
FILLABLE_NAMES: list[str] = [n for n in ALL_FEATURE_NAMES if n in _FILLABLE]
# コードの情報のうち、Lizard で読めるファイルが 0 個の版で値が決まらない（0 個の平均・最大）ので 0 を入れている 4 個。
# 0 は代わりの値にあたるので、選び直しで 6 件とも外す（§3.5 の 2。pretrained_encoders/design.md §13.9.4 の②。2026-12-17 本人決定）。
# 表には印の列が無いので、決まった一覧で数える
UNDEFINED_WITHOUT_CODE: list[str] = [n for n in ALL_FEATURE_NAMES
                                     if n in {"complexity_mean", "complexity_max", "nesting_depth_mean", "nesting_depth_max"}]
# 負の値が正しくありうる特徴量（それ以外で −1 が出たら、代わりの値も出せなかった印として数える）
SIGNED_FEATURES = {"weighted_vote_score"}

CHUNK_ROWS = 100_000          # 配列のかたまりの行数（§2.3）
PERIOD_PRETRAIN = "pretrain"  # 期間の名前（後で評価期間を足すときは別の名前のファイルにする。§2.4）
PERIOD_EVAL = "eval"          # 評価期間の表（5 版をまとめて 1 つ。§2.1・§2.4。2026-10-18 追加）
PERIODS = (PERIOD_PRETRAIN, PERIOD_EVAL)

# ── 相関で絞る（§3） ──────────────────────────────────
SPEARMAN_THRESHOLD = 0.7      # |ρ| ≥ 0.7（AutoSpearman・Kraemer ら 2003）
# 6 件をまとめる決まり（過半数 k・平均・割合 2/3 の ratio）は 2026-12-16 に消した。相関はリポジトリごとに見る（§3.5 の 4・6）
