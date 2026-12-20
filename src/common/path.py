"""使用するPATHの一覧"""
from pathlib import Path

ROOT = Path(__file__).parents[2]
DEFAULT_CONFIG = ROOT/"src"/"common"
DEFAULT_DATA_DIR = ROOT/"data"
RAW_DIR = DEFAULT_DATA_DIR/"raw"            # 集めたもの（collected・change_contents）
TABLES_DIR = DEFAULT_DATA_DIR/"tables"      # 特徴量の表（features）・相関の結果（selection）・コードの情報（code_features）
MODELS_DIR = DEFAULT_DATA_DIR/"models"      # 学習したエンコーダ
RESULTS_DIR = DEFAULT_DATA_DIR/"results"    # 分析の出力（analysis/ と同じ並び）