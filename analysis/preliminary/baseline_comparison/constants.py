"""baseline_comparison の設定値（design.md）。"""
from src.config.path import DEFAULT_DATA_DIR

# 出力：<OUTPUT_ROOT>/<model>/<features>/<retrain>/<project>/<version>/（design.md §5）
OUTPUT_ROOT = DEFAULT_DATA_DIR / "analysis" / "preliminary_analysis" / "baseline_comparison"
TRIAL_DIR = "_trial"            # --max-days で回したときの出力（本番と分ける。design.md §4）

# 今あるもの（design.md §0・§3.3。ほかは決まったら足す）
MODELS = ("brf",)               # Balanced Random Forest（上中・伊原 2024）
FEATURE_SETS = ("selected",)    # そのリポジトリの選び直し後の一覧（feature_set.model_features）
RETRAINS = ("daily",)           # 評価日ごとに全期間で作り直す

WINDOW_LABEL = "all"            # predictions・metrics の window の列（全期間。design.md §5）
DEFAULT_SEEDS = (0,)            # seed は 1 つ（design.md §3.2。2026-12-18 本人判断）

# 書き出すファイル（design.md §5）
METRICS_FILE = "metrics.csv"
PREDICTIONS_FILE = "predictions.csv.gz"
METRICS_PARTIAL = "metrics.partial.csv"
PREDICTIONS_PARTIAL = "predictions.partial.csv.gz"
RUN_META_FILE = "run_meta.json"
ERROR_PREFIX = "error: "        # 1 日の例外の印（design.md §4。もう一度回すと取り直す）
