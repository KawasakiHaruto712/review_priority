# features：特徴量・目的変数・表

特徴量と目的変数を計算し、**表として書き出し**、表を読んで**特徴量を選び直す**部品です。
2026-12-21 の構成の一新で、前の `pretrained_encoders` の特徴量・ラベル・レコードの部品と、`feature_table`（表と選び直し）をここにまとめました。

- 候補の特徴量は 79 個（既存の 15 個 ＋ 新しい 52 個 ＋ コードの情報の 12 個）。使う一覧はリポジトリごとに選び直したもの（`feature_set.py`）。
- 表は、事前学習と下流の分析（`lookback_window`・`concept_drift_detection`・`concept_drift_cause`・`data_drift`・`baseline_comparison`）が共通に読みます。
- 設計書は `docs/design/feature_table.md`（表と選び直し）と `docs/design/pretrained_encoders.md` §11・§13（特徴量の定義と、値が出せないときの代わりの値）。どちらも git の外。用語は **Change**（Gerrit）で統一。

## 📁 ファイル構成

| ファイル | 説明 |
|---------|------|
| `bug_metrics.py`・`change_metrics.py`・`developer_metrics.py`・`project_metrics.py`・`refactoring_metrics.py`・`review_metrics.py` | 既存の 15 個の計算（下の「特徴量カテゴリ」） |
| `extra/` | 新しい 52 個（チケット自身・開発状況・待っている間など） |
| `code/` | コードの情報の 12 個（版ごとに計算して表に置く。下の「コードの情報」） |
| `feature_builder.py`・`fast_index.py` | 計測点ごとに特徴量を並べる・高速の集計 |
| `record_builder.py` | 計測点 × その時点で Open な Change のレコードを作る |
| `label_builder.py` | 目的変数（`reviewed_within_delta`：t から 1 日以内に人のレビューが付くか） |
| `review_utils.py` | 人のレビューの取り出し |
| `table_constants.py` | 表の置き場所・79 個と 20 個（代わりの値の印）の並び・閾値 |
| `table.py`・`build_table.py` | 表を作る・保存・読み込み（`ensure_table`・`load_table`）。`build_table.py` が入口 |
| `fingerprint.py` | 表の指紋（作ったときのコード・設定・入力のハッシュ）と期間 |
| `sets.py` | 表から日ごとの集合（TSet）を作る |
| `autospearman.py`・`selection.py`・`select_features.py` | 特徴量の選び直し。`select_features.py` が入口 |
| `feature_set.py` | リポジトリごとに使う特徴量の一覧（`model_features`） |

## 🚀 表を作る・選び直す

```bash
# 1. 事前学習の表（1 件で失敗しても止めずに次へ進み、最後に失敗したものを出す）
python3 -m src.features.build_table [project ...]

# 2. 評価期間の表（5 版をまとめて 1 つ）
python3 -m src.features.build_table [project ...] --period eval

# 3. 特徴量の選び直し（表を読むだけ。数分。どれかの表がなければ止める）
python3 -m src.features.select_features [project ...]
```

- project を指定しなければ、`src/common/settings.py` の `PROJECTS`（6 件）を回す。
- 使う特徴量に代わりの値が入っていたら、表を書いた後に止めて知らせる（選び直しの前提が崩れているため）。評価期間の表の始まりがデータの始まりより前になるときも止める。
- すでに表があれば、指紋がそろっていれば飛ばし、違えば止めて知らせる（作り直しは `--overwrite`）。

### 表（`docs/design/feature_table.md` §2）

- **期間**：事前学習の表はデータの始まり 〜 最後の締め（最後の評価の版の 1 つ前のリリースの公開日の前日の終わり）までで、版ごとに切り出して使う（`sets.day_sets_until`）。評価期間の表は、下流が使う最も早い日 〜 最後の評価の版の公開日（`fingerprint.eval_range`）。
- **行**：事前学習と同じレコード（0 時のレコードと、日の途中で Open になったレコード）。(t, 番号) の昇順。
- **列**：

| 列 | 型 | 中身 |
|---|---|---|
| `change_id` | int64 | チケットの番号 |
| `t`・`created`・`decision_time`・`open_until` | datetime64[us] | 予測の時点・作成・最後に閉じた時刻・t を含む Open の期間の終わり（ないものは NaT） |
| `label` | float64 | 正解ラベル（t から 1 日以内に人のレビューが付くか） |
| `features` | float64（行数 × 79） | 並びは `feature_names`（既存 15 → チケット自身 13 → 開発状況 22 → 待っている間 17 → コードの情報 12） |
| `filled` | bool（行数 × 20） | 並びは `filled_names`。値が出せずに代わりの値を入れたら True。**モデルには入れない**（選び直しと、論文に書く割合のため） |

- コードの情報の 12 個は、版ごとの表（`data/tables/code_features/<repo>/shards/`）から、t の時点で最新の版の値を引く。
  最新の版の中身が取れないレコードは表に入れず、数を `<期間>_meta.json` の `result.code_unavailable_records` に残す。
  版ごとの表が 100 分そろっていない・`error` の版があるときは、表を作らずに止まる。
- 形式は numpy の npz（圧縮なし）、精度は float64。作るときはレコードを溜めず、数値の配列のかたまりへ詰めながら作る（メモリ 16 GB で qtbase の約 337 万件を扱うため）。

```
data/tables/features/<project>/
  pretrain.npz・eval.npz               # 表
  pretrain_meta.json・eval_meta.json   # 作った条件（指紋・コードのコミット・定数・入力のハッシュ・行数・代わりの値の件数・かかった時間）
```

```python
from src.features.table import load_table

tab = load_table("qtbase")                                          # 79 個すべて
tab = load_table("qtbase", features=["lines_added", "dir_count"])   # 列を選ぶ（並びは指定どおり）
tab["features"], tab["feature_names"], tab["filled"], tab["t"], tab["label"]
```

集合（その日に Open なチケット）は、`sets.py` で `t` の日付ごとに行をまとめれば事前学習と同じに作れる。

### 特徴量の選び直し（`docs/design/feature_table.md` §3.5。2026-12-16 から）

79 個から、**リポジトリごと**に次の順で外す。

1. **代わりの値が 1 件でも入る特徴量**：事前学習の表と評価期間の表の両方の印（`filled`）で数える。出典のある代わりの値でも外す。
   コードの情報の平均・最大の 4 個（`complexity_mean`・`complexity_max`・`nesting_depth_mean`・`nesting_depth_max`）も、6 件とも外す
   （読めるファイルが 0 個の版では値が決まらず 0 を入れているため。`table_constants.UNDEFINED_WITHOUT_CODE`。2026-12-17）。
2. **値が一定の列**：事前学習の表で値が 1 種類しかない列（AutoSpearman どおり）。
3. **相関**：残った候補だけで、事前学習の表の全レコードから Spearman の順位相関を出し、|ρ| ≥ 0.7 の組に
   **AutoSpearman の 1 段目**（Jiarpakdee ら 2018）を当てる。VIF の 2 段目は使わない（前例 Khatoonabadi 2024）。

2・3 は、最初の評価の版の締めまでの行だけで見る（リリースごとには選び直さない）。
残った一覧は `feature_set.py` にリポジトリごとに書く（実行の後に照らし合わせてから）。

```
data/tables/selection/
  corr_<project>.csv・pairs_<project>.csv・steps_<project>.csv   # 相関行列・|ρ| ≥ 0.7 の組・AutoSpearman の手順
  selected.csv            # リポジトリ × 79 個ごとに、残るか（kept）・落ちた理由（filled／undefined／constant／correlation）
  feature_summary.csv     # 代わりの値を入れた割合（事前学習・評価期間）と 0 でない値の割合
  selection_meta.json     # 使った 2 つの表の条件と、閾値・残った数
```

## 🧮 コードの情報（`code/`。`docs/design/pretrained_encoders.md` §13.9）

塊 3 個・複雑度 3 個・ネストの深さ 3 個・メソッド 3 個の計 12 個を、**版ごとに 1 回**計算して表に置く。
材料は版の中身（`src/collectors/change_contents/` の出力。マージの版は Auto Merge 側も）。外部へのアクセスはしない。

```bash
# 試し：go の、Change の番号の下 2 桁が 00 の版だけ
python3 -m src.features.code go --shards 0

# 全部の版（6 件。--workers で並べる）
python3 -m src.features.code --workers 4

# Auto Merge を取り終えた後などに、取れなかった版のある分だけ計算し直す
python3 -m src.features.code --redo-unavailable
```

- 表：`data/tables/code_features/<repo>/shards/<下 2 桁>.csv.gz`（1 行 1 版）と `summary.json`。
  列は Change の番号・版の番号・SHA・状態（`ok`・`unavailable`・`error`）・理由・変更前の種類・12 個・確かめの数。
- 止まっても、同じコマンドで続きから（書き終えた分は飛ばす）。同時に動かさないよう `<repo>/.lock` を置く。
- レコードから引くのは `code/index.py` の `CodeFeatureIndex`（t の最新の版の値。中身の取れない版なら None ＝ そのレコードを使わない）。
- Lizard は 1.26.1 に固定（違えば止める）。
- 中身が 512 KiB を超えるファイルは、使い捨ての別プロセスで Lizard に読ませる（`code/lizard_isolated.py`。値は同じ）。
  大きいファイルを読むメモリが返されずに積み上がり、qtcreator を 6 プロセスで回したときにメモリが足りなくなったため（§13.9.7 m）。

## 📚 既存の 15 個の説明

以下は、もとからある 15 個（`*_metrics.py`）の説明です。

## 🔧 特徴量カテゴリ

### 🐛 バグメトリクス (`bug_metrics.py`)
- **`calculate_bug_fix_confidence`**: バグ修正の確信度（0-2スコア）
  - タイトル・説明文からバグ修正パターンを検出
  - バグトラッキングシステムのID参照を検出

### 📊 変更メトリクス (`change_metrics.py`)
- **`calculate_lines_added`**: 追加行数
- **`calculate_lines_deleted`**: 削除行数
- **`calculate_files_changed`**: 変更ファイル数
- **`calculate_elapsed_time`**: 作成からの経過時間（時間）
- **`calculate_revision_count`**: リビジョン数
- **`check_test_code_presence`**: テストコードの存在確認

### 👥 開発者メトリクス (`developer_metrics.py`)
- **`calculate_past_report_count`**: 過去のレポート数
- **`calculate_recent_report_count`**: 最近のレポート数
- **`calculate_merge_rate`**: 全体マージ率
- **`calculate_recent_merge_rate`**: 最近のマージ率

### 🏗️ プロジェクトメトリクス (`project_metrics.py`)
- **`calculate_days_to_feature_release`**: 次の機能リリース（新しい機能を含む定期的なリリース）までの日数（旧名 `calculate_days_to_major_release`）
  - 次のリリースが表にないとき、`observation_end`（観測の終わり）を渡せばそこまでの日数（下限）、渡さなければ -1（2026-10-18 追加）
- **`calculate_predictive_target_ticket_count`**: 予測対象チケット数
- **`calculate_reviewed_lines_in_period`**: 期間内レビュー行数
- **`add_lines_info_to_dataframe`**: 行数情報の追加

### 🔄 リファクタリングメトリクス (`refactoring_metrics.py`)
- **`calculate_refactoring_confidence`**: リファクタリング確信度
  - コード整理・構造改善パターンの検出

### 📝 レビューメトリクス (`review_metrics.py`)
- **`calculate_uncompleted_requests`**: 未完了リクエスト数
  - レビューコメントの未対応数を計算

## 📊 特徴量ベクトル

全ての特徴量を組み合わせて、16次元の特徴量ベクトルを生成：

```python
feature_vector = [
    bug_fix_confidence,      # バグ修正確信度 (0-2)
    lines_added,             # 追加行数
    lines_deleted,           # 削除行数  
    files_changed,           # 変更ファイル数
    elapsed_time,            # 経過時間（時間）
    revision_count,          # リビジョン数
    test_code_presence,      # テストコード存在 (0/1)
    past_report_count,       # 過去レポート数
    recent_report_count,     # 最近レポート数
    merge_rate,              # マージ率 (0-1)
    recent_merge_rate,       # 最近マージ率 (0-1)
    days_to_feature_release, # 次の機能リリースまでの日数
    open_ticket_count,       # オープンチケット数
    reviewed_lines_in_period, # 期間内レビュー行数
    refactoring_confidence,  # リファクタリング確信度 (0-1)
    uncompleted_requests     # 未完了リクエスト数
]
```

## 🚀 使用方法

### 単一特徴量の計算

```python
from src.features.bug_metrics import calculate_bug_fix_confidence
from src.features.change_metrics import calculate_lines_added

# バグ修正確信度の計算
title = "Fix memory leak in compute service"
description = "Closes-Bug: #1234567"
bug_confidence = calculate_bug_fix_confidence(title, description)

# 追加行数の計算
lines_added = calculate_lines_added(change_data)
```

### 全特徴量の一括計算

```python
from src.learning.irl_models import ReviewPriorityDataProcessor

processor = ReviewPriorityDataProcessor()
changes_df = processor.load_openstack_data()[0]

# 全特徴量を含むDataFrameを生成
features_df = processor.extract_features(
    changes_df, 
    analysis_time=datetime.now()
)
```

## 📈 特徴量の意味と解釈

### 高優先度を示す特徴量
- **高いバグ修正確信度**: セキュリティ・安定性に影響
- **多い削除行数**: 技術的負債の解消
- **テストコード存在**: 品質保証済み
- **高いマージ率**: 承認されやすい変更
- **リリース直前**: 緊急性が高い

### 低優先度を示す特徴量
- **多いオープンチケット**: リソースが分散
- **高いリファクタリング確信度**: 機能追加より優先度低
- **多い未完了リクエスト**: 対応が困難

## 🎯 特徴量エンジニアリング

### 正規化
```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
normalized_features = scaler.fit_transform(features)
```

### 欠損値処理
```python
# 数値特徴量のデフォルト値
default_values = {
    'lines_added': 0,
    'lines_deleted': 0,
    'files_changed': 1,
    'elapsed_time': 0.0,
    'merge_rate': 0.5
}
```

## 📊 統計情報の例

```
特徴量統計:
├── bug_fix_confidence: 平均=0.3, 標準偏差=0.6
├── lines_added: 平均=45.2, 標準偏差=89.1  
├── lines_deleted: 平均=23.1, 標準偏差=67.3
├── files_changed: 平均=3.2, 標準偏差=5.1
├── merge_rate: 平均=0.78, 標準偏差=0.25
└── days_to_feature_release: 平均=120.5, 標準偏差=98.7
```

## ⚡ パフォーマンス最適化

1. **ベクトル化**: NumPy/Pandasを使用した高速計算
2. **キャッシュ**: 重い計算結果のメモリ保存
3. **並列処理**: 複数特徴量の同時計算
4. **増分更新**: 新規データのみの特徴量計算

## ⚠️ 注意事項

1. **データ品質**: 欠損値・異常値の適切な処理
2. **スケール**: 特徴量間のスケール差に注意
3. **相関**: 高相関特徴量の冗長性
4. **時系列**: 時間依存する特徴量の考慮

## 🔧 拡張方法

新しい特徴量の追加：

```python
def calculate_new_metric(change_data):
    """新しいメトリクスの計算"""
    # 計算ロジックを実装
    return metric_value

# 特徴量ベクトルに追加
feature_columns.append('new_metric')
```
