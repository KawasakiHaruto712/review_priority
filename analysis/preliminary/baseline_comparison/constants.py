"""baseline_comparison の設定値（design.md）。"""
from src.common.path import RESULTS_DIR

# 出力：<OUTPUT_ROOT>/<model>/<features>/<retrain>/<project>/<version>/（design.md §5）
OUTPUT_ROOT = RESULTS_DIR / "preliminary" / "baseline_comparison"
TRIAL_DIR = "_trial"            # --max-days で回したときの出力（本番と分ける。design.md §4）

# 今あるもの（design.md §9.3・§9.4。2026-12-24 に 6 モデル・2 通り・2 通りにした）
# brf ＝ Balanced RF（上中ら 2024）、rf ＝ Random Forest（Fan ら 2018 など）、xgboost（Azeem ら 2020）、
# lightgbm（Islam ら 2022）、gpp（Yang ら 2024）、multicr（Chouchen ら 2024）
MODELS = ("brf", "rf", "xgboost", "lightgbm", "gpp", "multicr")
FEATURE_SETS = ("old14", "selected")    # 従来の 14 個／そのリポジトリの選び直し後の一覧（feature_set.model_features）
RETRAINS = ("release", "daily")         # リリースごとに 1 回（§9.2）／評価日ごとに全期間で作り直す（§3.1。brf だけ）

# 回すもの（design.md §9.7）。上から順に回し、「回すか」が False の行は飛ばす。
# --model・--features・--retrain を付けると、合う行だけを「回すか」に関係なく回す
RUNS = [
    # モデル      特徴量       作り直し     繰り返し  回すか
    ("brf",      "old14",    "release",  5,  True),
    ("brf",      "selected", "release",  5,  True),
    ("brf",      "selected", "daily",    1,  False),   # 12/20 に 1 回分は済み
    ("rf",       "old14",    "release",  5,  True),
    ("rf",       "selected", "release",  5,  True),
    ("xgboost",  "old14",    "release",  5,  True),
    ("xgboost",  "selected", "release",  5,  True),
    ("lightgbm", "old14",    "release",  5,  True),
    ("lightgbm", "selected", "release",  5,  True),
    ("gpp",      "old14",    "release",  5,  True),
    ("gpp",      "selected", "release",  5,  True),
    ("multicr",  "old14",    "release",  5,  True),
    ("multicr",  "selected", "release",  5,  True),
]

# 各モデルの設定（design.md §9.6。元の論文と著者のコードの値。書かれていないものは道具の既定。探索はしない）
MODEL_PARAMS: dict[str, dict] = {
    # 論文に記載なし。imbalanced-learn 0.14 の既定を明示（§3.2）
    "brf": {"n_estimators": 100, "sampling_strategy": "all", "replacement": True, "bootstrap": False},
    # Islam ら 2022 が Fan ら 2018 の手法を再現した値（論文とコード）。Fan らは誤分類の費用の比を件数の比にしている（balanced に当たる）
    "rf": {"n_estimators": 500, "max_depth": 5, "class_weight": "balanced"},
    # Azeem ら 2020 の別の手法 CARTESIAN の公開コード。木の数は道具の既定（100 本）。
    # scale_pos_weight は元の 6 ではなく、版ごとの学習の区間の 負例の数 ÷ 正例の数（models.py で入れる）
    "xgboost": {"n_estimators": 100, "learning_rate": 0.08, "max_depth": 7, "min_child_weight": 1.1, "subsample": 0.886,
                "colsample_bytree": 0.886, "gamma": 0.1, "reg_lambda": 10},
    # Islam ら 2022 の論文とコード（一致）
    "lightgbm": {"learning_rate": 0.01, "n_estimators": 500, "class_weight": "balanced", "subsample": 0.9, "subsample_freq": 1},
    # 層と隠れ層は Yang ら 2024 の論文、ほかは公開コード。relevance はレビューされる Change の学習の正解（§9.4）
    "gpp": {"num_layers": 3, "hidden_channels": 180, "num_timesteps": 1, "dropout": 0.0, "lr": 0.01, "weight_decay": 5e-4,
            "epochs": 5, "relevance": 4.0},
    # Chouchen ら 2024 の論文 §4.3・表 3。下の 4 つは論文に書かれておらず、公開コードと道具（MOEA Framework）の値：
    # 変化の後の木の深さの上限・交叉で枝のほうを選ぶ確率・IBEA の κ・超体積の参照点
    "multicr": {"population": 500, "evaluations": 100_000, "crossover_rate": 0.9, "mutation_rate": 0.1, "max_init_depth": 10,
                "max_variation_depth": 10, "function_crossover_probability": 0.8, "ibea_kappa": 0.05, "hypervolume_rho": 2.0},
}

WINDOW_LABEL = "all"            # predictions・metrics の window の列（全期間。design.md §5）
PARTS_DIR = "_parts"            # release：済んだ seed ごとのファイル（§9.8。版の全部の seed が済んだらまとめて消す）
MODELS_DIR = "models"           # release：gpp の重み・multicr の規則（§9.8）

# 書き出すファイル（design.md §5）
METRICS_FILE = "metrics.csv"
PREDICTIONS_FILE = "predictions.csv.gz"
METRICS_PARTIAL = "metrics.partial.csv"
PREDICTIONS_PARTIAL = "predictions.partial.csv.gz"
RUN_META_FILE = "run_meta.json"
ERROR_PREFIX = "error: "        # 1 日の例外の印（design.md §4。もう一度回すと取り直す）
