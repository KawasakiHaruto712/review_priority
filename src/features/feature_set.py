"""モデルに入れる特徴量の一覧（design.md §12.5・§16.1。2026-10-18 追加、2026-12-16 にリポジトリごとに改めた）。

選び直し（feature_table/design.md §3.5）で残った特徴量の名前を、リポジトリごとにここへコードとして直接書く
（selection の CSV を実行時に読まない：CSV が変わったときに、知らないうちに特徴量が変わるのを防ぐため）。
名前は feature_table の表の 79 個（ALL_FEATURE_NAMES）にあるものだけで、並びは表の並び。
モデルの入力の並び（エンコーダの入力の数・Scaler・config.json・寄与度分析）はすべて model_features(project) を使う。
このファイルは表の値に効かないので、表の指紋の材料に入れない（feature_table/design.md §2.5）。

2026-12-16：6 件共通の MODEL_FEATURES（2026-10-18 の割合 2/3 の決まりで残した 55 個）は消した（本人判断。design.md §16.1）。
直し忘れた場所が古い 55 個のまま黙って動かず、読み込みで止まるようにするため。
"""

# 従来の 15 個から recent_merge_rate を外した 14 個（6 リポジトリで同じ。design.md §18.1。2026-12-24）。
# 従来モデルとの比較の段階 1 だけで使う（RQ1・RQ2・寄与度・データ変動では使わない）
OLD14: list[str] = [
    "bug_fix_confidence", "lines_added", "lines_deleted", "files_changed", "elapsed_time", "revision_count",
    "test_code_presence", "past_report_count", "recent_report_count", "merge_rate", "days_to_feature_release",
    "open_ticket_count", "reviewed_lines_in_period", "refactoring_confidence",
]
SELECTED_NAME, OLD14_NAME = "selected", "old14"
FEATURE_SET_NAMES = (SELECTED_NAME, OLD14_NAME)

# リポジトリ → 残った特徴量（表の並び）。選び直しの結果を確かめてから書く（design.md §16.1・§16.7 の 2）。
# 2026-12-18 記入：selection/selected.csv の kept = 1 をそのまま写した（selection_meta.json の created_at 2026-12-18T06:20:06Z、
# |ρ| のしきい値 0.7。表はコミット 1043759 の時点のコードで 12/16〜17 に作り直したもの、選び直しは 24410b2）。
MODEL_FEATURES_BY_PROJECT: dict[str, list[str]] = {
    "qtbase": [  # 51 個
        "bug_fix_confidence", "lines_added", "elapsed_time", "test_code_presence", "recent_report_count",
        "merge_rate", "days_to_feature_release", "open_ticket_count", "reviewed_lines_in_period",
        "refactoring_confidence", "is_main_branch", "dir_count", "subsystem_count", "file_ext_count", "files_added",
        "files_deleted", "subject_word_count", "message_word_count", "is_documentation", "is_feature",
        "has_issue_ref", "has_mention", "ref_other_changes", "is_in_series", "changes_created_7d",
        "changes_created_7d_same_dir", "closed_per_week_60d", "merge_ratio_60d", "core_first_response_days",
        "avg_days_to_merge", "file_recent_merges", "file_developer_count", "active_core_count",
        "non_core_change_ratio", "created_weekday_utc", "created_hour_utc", "commenter_count", "inline_comment_count",
        "weighted_vote_score", "author_comment_count", "bot_event_count", "first_response_is_bot",
        "last_comment_has_mention", "was_restored", "hunks_added_only", "hunks_deleted_only", "hunks_mixed",
        "nesting_depth_delta", "methods_added", "methods_deleted", "methods_modified",
    ],
    "qtcreator": [  # 49 個
        "bug_fix_confidence", "elapsed_time", "revision_count", "test_code_presence", "recent_report_count",
        "merge_rate", "days_to_feature_release", "open_ticket_count", "reviewed_lines_in_period",
        "refactoring_confidence", "is_main_branch", "dir_count", "subsystem_count", "file_ext_count", "files_added",
        "files_deleted", "subject_word_count", "message_word_count", "is_documentation", "is_feature",
        "has_issue_ref", "has_mention", "ref_other_changes", "is_in_series", "depends_on_count",
        "open_same_file_changes", "changes_created_7d", "changes_created_7d_same_dir", "closed_per_week_60d",
        "core_first_response_days", "file_recent_merges", "file_developer_count", "active_core_count",
        "non_core_change_ratio", "created_weekday_utc", "created_hour_utc", "inline_comment_count",
        "weighted_vote_score", "author_comment_count", "first_response_is_bot", "last_comment_has_mention",
        "was_restored", "hunks_added_only", "hunks_deleted_only", "hunks_mixed", "nesting_depth_delta",
        "methods_added", "methods_deleted", "methods_modified",
    ],
    "wikimedia_mediawiki_core": [  # 47 個
        "bug_fix_confidence", "lines_deleted", "elapsed_time", "revision_count", "test_code_presence",
        "recent_report_count", "merge_rate", "days_to_feature_release", "reviewed_lines_in_period",
        "refactoring_confidence", "is_main_branch", "subsystem_count", "change_entropy", "file_ext_count",
        "files_added", "files_deleted", "subject_word_count", "message_word_count", "is_documentation", "is_feature",
        "has_issue_ref", "has_mention", "ref_other_changes", "is_in_series", "depends_on_count", "changes_created_7d",
        "changes_created_7d_same_dir", "closed_per_week_60d", "file_recent_merges", "active_core_count",
        "non_core_change_ratio", "created_weekday_utc", "created_hour_utc", "commenter_count", "inline_comment_count",
        "weighted_vote_score", "author_comment_count", "first_response_is_bot", "recheck_count",
        "last_comment_has_mention", "was_restored", "hunks_added_only", "hunks_deleted_only", "nesting_depth_delta",
        "methods_added", "methods_deleted", "methods_modified",
    ],
    "qtdeclarative": [  # 51 個
        "bug_fix_confidence", "lines_deleted", "elapsed_time", "test_code_presence", "recent_report_count",
        "merge_rate", "days_to_feature_release", "open_ticket_count", "reviewed_lines_in_period",
        "refactoring_confidence", "is_main_branch", "dir_count", "subsystem_count", "file_ext_count", "files_added",
        "files_deleted", "subject_word_count", "message_word_count", "is_documentation", "is_feature",
        "has_issue_ref", "has_mention", "ref_other_changes", "is_in_series", "depends_on_count",
        "open_same_file_changes", "changes_created_7d", "changes_created_7d_same_dir", "merge_ratio_60d",
        "core_first_response_days", "merge_ratio_total", "file_recent_merges", "file_developer_count",
        "active_core_count", "non_core_change_ratio", "created_weekday_utc", "created_hour_utc", "commenter_count",
        "inline_comment_count", "weighted_vote_score", "author_comment_count", "bot_event_count",
        "first_response_is_bot", "last_comment_has_mention", "was_restored", "hunks_added_only", "hunks_deleted_only",
        "nesting_depth_delta", "methods_added", "methods_deleted", "methods_modified",
    ],
    "go": [  # 50 個
        "bug_fix_confidence", "lines_deleted", "elapsed_time", "revision_count", "test_code_presence",
        "recent_report_count", "merge_rate", "days_to_feature_release", "open_ticket_count",
        "reviewed_lines_in_period", "refactoring_confidence", "is_main_branch", "dir_count", "subsystem_count",
        "change_entropy", "file_ext_count", "files_added", "files_deleted", "subject_word_count",
        "message_word_count", "is_documentation", "is_feature", "has_issue_ref", "has_mention", "ref_other_changes",
        "is_in_series", "changes_created_7d", "changes_created_7d_same_dir", "closed_per_week_60d",
        "file_recent_merges", "file_developer_count", "active_core_count", "non_core_change_ratio",
        "created_weekday_utc", "created_hour_utc", "commenter_count", "inline_comment_count", "weighted_vote_score",
        "author_comment_count", "bot_event_count", "first_response_is_bot", "recheck_count",
        "last_comment_has_mention", "was_restored", "hunks_added_only", "hunks_deleted_only", "nesting_depth_delta",
        "methods_added", "methods_deleted", "methods_modified",
    ],
    "typo3_cms": [  # 49 個
        "bug_fix_confidence", "lines_deleted", "elapsed_time", "revision_count", "test_code_presence",
        "recent_report_count", "merge_rate", "days_to_feature_release", "open_ticket_count",
        "reviewed_lines_in_period", "refactoring_confidence", "is_main_branch", "subsystem_count", "change_entropy",
        "file_ext_count", "files_added", "files_deleted", "subject_word_count", "message_word_count",
        "is_documentation", "is_feature", "has_issue_ref", "has_mention", "ref_other_changes", "is_in_series",
        "open_same_file_changes", "changes_created_7d", "changes_created_7d_same_dir", "closed_per_week_60d",
        "merge_ratio_60d", "core_first_response_days", "active_core_count", "non_core_change_ratio",
        "created_weekday_utc", "created_hour_utc", "commenter_count", "inline_comment_count", "weighted_vote_score",
        "author_comment_count", "first_response_is_bot", "recheck_count", "last_comment_has_mention", "was_restored",
        "hunks_added_only", "hunks_deleted_only", "nesting_depth_delta", "methods_added", "methods_deleted",
        "methods_modified",
    ],
}


class NoFeatureListError(KeyError):
    """そのリポジトリの特徴量の一覧がまだない（design.md §16.1）。"""


def model_features(project: str, feature_set: str = SELECTED_NAME) -> list[str]:
    """そのリポジトリのモデルに入れる特徴量の並び（コピーを返す）。一覧がなければ止める。

    feature_set："selected"（既定。選び直した一覧）か "old14"（従来の 14 個。design.md §18.1）。
    """
    if feature_set not in FEATURE_SET_NAMES:
        raise ValueError(f"特徴量の一覧の名前は {FEATURE_SET_NAMES} のどれかです（いま {feature_set!r}）")
    if feature_set == OLD14_NAME:
        return list(OLD14)
    if project not in MODEL_FEATURES_BY_PROJECT:
        raise NoFeatureListError(
            f"[{project}] 12/16 の選び直しの特徴量の一覧がありません（features/feature_set.py の MODEL_FEATURES_BY_PROJECT。"
            f"選び直しの結果を確かめてから書く。design.md §16.1）")
    return list(MODEL_FEATURES_BY_PROJECT[project])
