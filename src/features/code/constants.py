"""コードの情報から作る特徴量の定数（design.md §13.9）。"""
from __future__ import annotations

from src.config.path import DEFAULT_DATA_DIR

# 12 個（§13.9.3 の表の順）
HUNK_FEATURES = ["hunks_added_only", "hunks_deleted_only", "hunks_mixed"]
COMPLEXITY_FEATURES = ["complexity_mean", "complexity_max", "complexity_delta"]
NESTING_FEATURES = ["nesting_depth_mean", "nesting_depth_max", "nesting_depth_delta"]
METHOD_FEATURES = ["methods_added", "methods_deleted", "methods_modified"]
CODE_FEATURES: list[str] = HUNK_FEATURES + COMPLEXITY_FEATURES + NESTING_FEATURES + METHOD_FEATURES

# 置き場所
CONTENTS_DIR = DEFAULT_DATA_DIR / "change_contents"          # 版の中身（src/collectors/change_contents の出力先）
OUTPUT_ROOT = DEFAULT_DATA_DIR / "analysis" / "preliminary_analysis" / "code_features"   # <OUTPUT_ROOT>/<repo>/

# 道具（§13.9.1）。版が違えば値が変わりうるので、違えば止める
LIZARD_VERSION = "1.26.1"
LIZARD_EXTENSIONS = ["nd"]           # ネストの深さ（lizard_ext/lizardnd.py）

# git
EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"     # 親の無い最初のコミットの変更前（§13.9.4 の最後）
REGULAR_MODES = {"100644", "100755"}                          # Lizard に渡すのは普通のファイルだけ（下の README・design §13.9.7）

# 表
SHARDS = 100                         # Change の番号の下 2 桁で分ける（1 つずつ書き終えるので、止まっても続きから）
CACHE_FILES = 20_000                 # Lizard の結果を覚えておくファイルの数（中身の SHA ごと。プロセスごと）
ISOLATE_BYTES = 512 * 1024           # 中身がこれを超えるファイルは使い捨ての別プロセスで Lizard に読ませる（design §13.9.7 m。メモリを OS に返すため）

# 版の状態
STATUS_OK = "ok"
STATUS_UNAVAILABLE = "unavailable"
REASON_NO_COMMIT = "版の中身が無い"
REASON_NO_PARENT = "変更前が無い"
REASON_NO_AUTOMERGE = "Auto Merge が無い"

# 変更前の種類（§13.9.2）
BEFORE_PARENT = "parent"             # 親が 1 つ
BEFORE_AUTOMERGE = "automerge"       # 親が 2 つ
BEFORE_FIRST_PARENT = "first_parent" # 親が 3 つ以上
BEFORE_EMPTY = "empty"               # 親が無い

# 表の列（値の 12 個のほかに、確かめのための列）
STAT_COLUMNS = ["files_in_diff", "lizard_files_now", "lizard_files_before", "recursion_files", "duplicate_method_files"]
TABLE_COLUMNS = ["change", "ps", "sha", "status", "reason", "before"] + CODE_FEATURES + STAT_COLUMNS
