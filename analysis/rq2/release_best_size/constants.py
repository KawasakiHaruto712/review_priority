"""release_best_size の設定値（RQ2：評価日ごとに適した日数 N。design.md §12）。

ほかの分析の出力ファイルを読むだけで、ほかの分析のコードは import しない（design.md §0）。
読み先・出力先は版の種類で切り替える（重みあり版は各フォルダの下の posw/）。
2026-12-22：3 時期（周期 ÷ 3）ごとの最良の N から、評価日ごとの 1 位に作り変えた（§12）。前の形は git の履歴にある。
"""
from pathlib import Path

from src.common.path import RESULTS_DIR

# ── 出力・読み先（set_variant_roots・variant.apply で版の種類に合わせる） ─────────
OUTPUT_ROOT = RESULTS_DIR / "rq2" / "release_best_size"
BASE_LOOKBACK_ROOT = RESULTS_DIR / "preliminary" / "lookback_window"   # 窓長の調査の N 別の結果
LOOKBACK_ROOT = BASE_LOOKBACK_ROOT


def set_variant_roots(variant_name: str) -> None:
    """読み先を版の種類に合わせる（重みあり版はフォルダの下の posw/）。出力先は variant.apply で切り替える。"""
    from src.model import variant
    global LOOKBACK_ROOT
    LOOKBACK_ROOT = variant.subdir(BASE_LOOKBACK_ROOT, variant_name)


# ── 対象 ─────────────────────────────────────────────
PROJECTS = ["qtbase", "qtcreator", "qtdeclarative", "wikimedia_mediawiki_core", "go", "typo3_cms"]   # 論文の表の並び

# N の候補（短い順）
SIZES = ("1d", "3d", "1w", "2w", "1M", "2M")
METRIC = "f1_plugin"          # 比べる指標（F1 値。plug-in）

# ── 偶然と比べる基準（§12.4 の 2。AI が決めた。結果は参考程度に扱う） ─────────────
# 入れ替えの単位は連続した日のかたまり（隣り合う日は学習の窓が重なって似るため、1 日ずつは入れ替えない）。長さ 2 通りで見る
CHANCE_BLOCK_DAYS = (7, 14)
CHANCE_REPEATS = 2000
CHANCE_SEED = 42

ENCODING = "utf-8-sig"        # Excel で開いても文字化けしないように


def metrics_path(project: str, version: str) -> Path:
    """評価日 × N × seed の指標。"""
    return LOOKBACK_ROOT / project / version / "metrics.csv"


def selected_path() -> Path:
    """窓長の調査で選んだ代表の N（リポジトリごと）。"""
    return LOOKBACK_ROOT / "report" / "selected_window.json"


def summary_path(project: str) -> Path:
    """窓長の調査の要約表（版の一覧をここの列から読む）。"""
    return LOOKBACK_ROOT / project / "summary" / f"summary_{METRIC}.csv"
