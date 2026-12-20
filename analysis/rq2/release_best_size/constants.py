"""release_best_size の設定値（リリースごとに適した日数 N。design.md）。

ほかの分析の出力ファイルを読むだけで、ほかの分析のコードは import しない（design.md §0）。
読み先・出力先は版の種類で切り替える（重みあり版は各フォルダの下の posw/）。
2026-12-21：特徴空間による選び方（feature_space_window の出力を読む側）は、その分析を消したので一緒に外し、
時間による選び方だけで回る形にした（構成の一新）。版の一覧は 4.1 の要約表の列から読む。
"""
from pathlib import Path

from src.common.path import RESULTS_DIR

# ── 出力 ─────────────────────────────────────────────
OUTPUT_ROOT = RESULTS_DIR / "rq2" / "release_best_size"

# ── 読み先（重みなし版の場所。set_variant_roots で版の種類に合わせる） ─────────
BASE_LOOKBACK_ROOT = RESULTS_DIR / "preliminary" / "lookback_window"   # 時間による選び方の N 別の結果
BASE_DETECTION_ROOT = RESULTS_DIR / "rq1" / "concept_drift_detection"  # 時間による選び方の精度表（評価時期の対応）
LOOKBACK_ROOT = BASE_LOOKBACK_ROOT
DETECTION_ROOT = BASE_DETECTION_ROOT


def set_variant_roots(variant_name: str) -> None:
    """読み先を版の種類に合わせる（重みあり版は各フォルダの下の posw/）。出力先は variant.apply で切り替える。"""
    from src.model import variant
    global LOOKBACK_ROOT, DETECTION_ROOT
    LOOKBACK_ROOT = variant.subdir(BASE_LOOKBACK_ROOT, variant_name)
    DETECTION_ROOT = variant.subdir(BASE_DETECTION_ROOT, variant_name)


# ── 対象 ─────────────────────────────────────────────
# 論文の 6 件（精度表の PROJECTS と同じ並び）
PROJECTS = ["qtbase", "qtcreator", "wikimedia_mediawiki_core", "qtdeclarative", "go", "typo3_cms"]
# 論文の表の並びと名前（表 5 と同じ）
PAPER_ORDER = ["qtbase", "qtcreator", "qtdeclarative", "wikimedia_mediawiki_core", "go", "typo3_cms"]
REPO_TEXT = {"qtbase": "qtbase", "qtcreator": "qtcreator", "qtdeclarative": "qtdeclarative",
             "wikimedia_mediawiki_core": "mediawiki/core", "go": "go", "typo3_cms": "TYPO3.CMS"}
METHODS = ("time_distance",)                                # 時間による選び方（2026-12-21：特徴空間による選び方は外した）
METHOD_LABEL = {"time_distance": "時間"}
SIZE_COLUMN = {"time_distance": "window"}                   # metrics.csv の N の列
SELECTED_FILE = {"time_distance": "selected_window.json"}

# N の候補（短い順。同点がそろったときはこの順で最初のもの。design.md §4）
SIZES = ("1d", "3d", "1w", "2w", "1M", "2M")
SIZE_TEXT = {"1d": "1日", "3d": "3日", "1w": "1週", "2w": "2週", "1M": "1ヶ月", "2M": "2ヶ月"}   # 論文 4.1 と同じ書き方

METRIC = "f1_plugin"          # 比べる指標（F1 値。plug-in）
N_COLS = 3                    # 評価時期の数（重みあり版の 3 × 3）
PHASE_NAMES = ("初期", "中期", "後期")   # 表示の向き（p0 ＝ 初期）の名前

ENCODING = "utf-8-sig"        # Excel で開いても文字化けしないように


def metrics_path(method: str, project: str, version: str) -> Path:
    """評価日 × N × seed の指標。"""
    return LOOKBACK_ROOT / project / version / "metrics.csv"


def daily_path(method: str, project: str, version: str) -> Path:
    """精度表の評価日 × 行 × seed の指標（day → position の対応を読む）。"""
    return DETECTION_ROOT / project / "set_transformer" / version / "daily_metrics.csv.gz"


def selected_path(method: str) -> Path:
    """4.1 で選んだ N（リポジトリごと）。"""
    return LOOKBACK_ROOT / "report" / SELECTED_FILE[method]


def summary_path(method: str, project: str) -> Path:
    """4.1 の要約表（版ごと・全体の平均。テストで突き合わせる。版の一覧もここの列から読む）。"""
    return LOOKBACK_ROOT / project / "summary" / f"summary_{METRIC}.csv"


def position_display(position: int) -> int:
    """保存物の評価時期（p0 ＝ リリース直前＝後期）を、表示の向き（p0 ＝ 初期）の番号にする。"""
    return N_COLS - 1 - int(position)
