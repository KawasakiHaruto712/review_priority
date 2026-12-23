# Review Priority

OSS のコードレビューで、**その日に優先してレビューされる Change を予測する**研究のコードです。
Gerrit から集めた Change から特徴量の表を作り、Set Transformer（その日に開いている Change の集合をまとめて見るモデル）で予測します。
そのうえで、**学習に使う過去の期間**（どの時期の Change を、どこまで遡って使うか）と予測精度の関係を分析します。

対象は 6 つのリポジトリ（qtbase・qtcreator・qtdeclarative・mediawiki/core・go・TYPO3.CMS）、分析の期間は 2022〜2024 年です。

2026-12-21 にディレクトリの構成を、部品の `src/`（機能ごと）と分析の `analysis/`（研究の流れの順）に分けました。

## 準備

- Python 3.12 以上
- `pip install -e .`（テストも回すなら `pip install -e .[test]`）
- どの入口も、リポジトリのいちばん上で `python -m <モジュール>` として回します。

## 構成

```
review_priority/
  README.md          このファイル（構成・論文との対応・回す順）
  src/               部品（機能ごと）
    collectors/      収集（Gerrit の Change・リリース・本流の一覧・版ごとのファイルの中身）
    features/        特徴量と目的変数の計算、表を作る、表の指紋、特徴量の選び直し
      code/          コードの情報（Lizard による複雑度など）
      extra/         追加した特徴量
    model/           Set Transformer・事前学習・保存と読み込み
    common/          パス・設定・ボットの判定・データの読み込み・図のフォント・並列
  analysis/          分析（研究の流れの順）
    background/      背景：change_lifetime・priority_distribution
    preliminary/     事前分析：baseline_comparison・lookback_window
    rq1/             RQ1：concept_drift_detection
    rq2/             RQ2：release_best_size
    discussion/      考察：data_drift・concept_drift_cause
  data/              （git に入れない）
    raw/             集めたデータ（collected・change_contents）
    tables/          特徴量の表（features）・相関の結果（selection）・コードの情報（code_features）
    models/          学習したエンコーダ
    results/         分析の出力（analysis/ と同じ並び）
    archive/         zip にした古いもの
  docs/              （git に入れない）引き継ぎのメモと設計書（docs/design/<分析の名前>.md）
  tests/             （git に入れない）
  writing/           （git に入れない）論文と発表資料（会議ごと）
  logs/              （git に入れない）実行のログ
```

- 分析のフォルダ名は、研究の流れや RQ の番号が変わっても変えません。RQ との対応は下の表に書きます。
- コードのコメントにある「design.md §2.5」のような参照は、`docs/design/<分析の名前>.md` のことです。

## 研究の流れと分析の対応

2026-12-20 の読み替えに合わせています（修論の章立ては未確定なので、章の番号は書きません）。

| 段 | 問い | 分析（`analysis/` の下） | 出力（`data/results/` の下） |
|---|---|---|---|
| 背景 | Change はどれだけ開いたままか・レビューの順番はどう偏るか | `background/change_lifetime`・`background/priority_distribution` | `background/` |
| 事前分析 | 開発状況を考慮した特徴量とモデルは、予測にどの程度寄与するか（従来研究のモデル・特徴量との比べ） | `preliminary/baseline_comparison` | `preliminary/baseline_comparison/` |
| 事前分析 | 学習に使う直前の日数（窓長 W）をいくつにするか | `preliminary/lookback_window` | `preliminary/lookback_window/` |
| RQ1 | 予測時点から離れた過去の期間にも、有用な Change はあるか（時期のずれ d × 評価日の精度表。日単位） | `rq1/concept_drift_detection` | `rq1/concept_drift_detection/` |
| RQ2 | 学習に適した期間の長さは、開発状況によって異なるか（評価日ごとに 1 位の N） | `rq2/release_best_size` | `rq2/release_best_size/` |
| 考察 | 精度が変わった時期に、特徴量の分布はずれていたか（データのずれ） | `discussion/data_drift` | `discussion/data_drift/` |
| 考察 | 精度が変わった時期に、モデルが頼る特徴量は変わったか（Integrated Gradients による寄与度） | `discussion/concept_drift_cause` | `discussion/concept_drift_cause/` |

- 2026-12-21 に、特徴空間上の距離で学習の日を選ぶ分析（`feature_space_window`）と、その結果と比べる分析（`selection_comparison`）は消しました。出力は `data/archive/` の zip にあります。
- 分析どうしの import は残しています（例：`release_best_size`・`data_drift`・`concept_drift_cause` は `concept_drift_detection` や `lookback_window` の出力や部品を使います）。

## 回す順

重い計算（事前学習・窓長の調査・精度表・寄与度）は研究室のサーバで回します。
多くの入口は `--variant` が要ります（`posw` ＝ 正例に重みを付けた版。今の結果はこちら）。

1. **集める**（`src/collectors`。詳しくは [src/collectors/README.md](src/collectors/README.md)）
   - Change：`python -m src.collectors.change_collector`
   - リリースの区切りと本流の一覧：`python -m src.collectors.build_release_table`
   - 版ごとのファイルの中身（コードの情報に使う）：`python -m src.collectors.change_contents.main --out <出力先>`
2. **コードの情報を計る**：`python -m src.features.code <リポジトリ>`
3. **特徴量の表を作る**（[src/features/README.md](src/features/README.md)）
   - 事前学習の表：`python -m src.features.build_table <リポジトリ ...>`
   - 評価期間の表：`python -m src.features.build_table <リポジトリ ...> --period eval`
   - 特徴量の選び直し：`python -m src.features.select_features <リポジトリ ...>`
4. **事前学習**（[src/model/README.md](src/model/README.md)）：`python -m src.model.build_encoders --variant posw`
5. **事前分析**
   - 窓長の調査：`python -m analysis.preliminary.lookback_window.main --mode run --variant posw`、そのあと `--mode select` で W を選ぶ
   - 従来研究のモデルとの比べ：`python -m analysis.preliminary.baseline_comparison.main`、表と図は `--mode report`
6. **RQ1**：`python -m analysis.rq1.concept_drift_detection.main --variant posw`
7. **RQ2**：`python -m analysis.rq2.release_best_size.main --variant posw`（5 と 6 の出力を読むだけ）
8. **考察**
   - 特徴量の分布：`python -m analysis.discussion.data_drift.main --variant posw`
   - 寄与度：`python -m analysis.discussion.concept_drift_cause.main --mode compute --variant posw`、そのあと `--mode extract`・`--mode plot`

背景の 2 つ（`analysis/background/`）は 1 のあとならいつでも回せます。

## テスト

`tests/` は git に入れていません。手元では次で回します（通信なし）。

```bash
PYTHONPATH=. python -m pytest tests -q
```

## 設定のファイル

- 収集の対象（リポジトリ・取得先・間隔）：`src/common/collect_targets.py`
- 分析で共通の設定（対象の 6 件・版・事前学習の設定）：`src/common/settings.py`
- データの置き場所：`src/common/path.py`（`RAW_DIR`・`TABLES_DIR`・`MODELS_DIR`・`RESULTS_DIR`）
- ボットの一覧：`src/common/bot_accounts.csv`（判定は `src/common/bot_detection.py`）

## 詳しい説明

- [src/README.md](src/README.md)：部品の全体
- [src/collectors/README.md](src/collectors/README.md)：収集
- [src/collectors/change_contents/README.md](src/collectors/change_contents/README.md)：版ごとのファイルの中身
- [src/features/README.md](src/features/README.md)：特徴量と表
- [src/model/README.md](src/model/README.md)：モデルと事前学習
- [src/common/README.md](src/common/README.md)：共通の部品と設定
- 各分析の README：`analysis/<段>/<分析>/README.md`