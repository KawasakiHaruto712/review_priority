# model：Set Transformer と事前学習

集合 Transformer の**事前学習エンコーダ＋汎用ヘッドを、評価する版ごとに作って保存**し、下流の分析（`lookback_window` 等）が **load して使い回す**ための**共有基盤**。
2026-12-21 の構成の一新で、前の `pretrained_encoders` のモデル・保存・事前学習の部品をここに置きました（特徴量の部品は `src/features/`、設定は `src/common/settings.py`）。

- 学習するのは **エンコーダ（表現）と汎用ヘッド**のみ。下流は凍結エンコーダの上で線形ヘッドを貼り直す（＝チューニング）。
- 本ディレクトリは **分析（`analysis/`）に依存しない**。特徴量の表（`src/features`）と設定（`src/common`）だけを使う。
- 詳細仕様は `docs/design/pretrained_encoders.md`（git の外）。用語は **Change**（Gerrit）で統一。

## 使い方

```bash
# N_REPEATS 個（既定）のエンコーダ＋汎用ヘッドを作成・保存（--variant は必須。posw ＝ 正例に重みを付けた版）
python -m src.model.build_encoders --variant posw

# 対象のリポジトリ・評価する版・個数を指定して作成（保存済みの seed は飛ばす）
python -m src.model.build_encoders --variant posw --project qtbase --version 6.10.0 --n 3
```

### 事前学習データ（評価する版ごと。2026-12-22 から）
- **プロジェクト開始 〜 評価する版の 1 つ前のリリースの公開日の、前日の終わりまで**（`settings.cutoff_for_version`。例：qtbase 6.10.0 の評価には 6.9.0 で締めたもの）。公開日は最初の評価日なので入れない。
- 1 リポジトリにつき 5 版 × 5 seed。保存先の名前は締めを前日にする前と同じなので、締めの違う古いエンコーダが残っていれば止まる（別の場所へ移してから作る）。
- 事前学習の表（`src/features` の `ensure_table(project, "pretrain")`）は最後の締めまであり、版ごとに締めの日までを切り出して集合を作る。

## 出力（保存フォーマット＝下流との約束事）

```
data/models/<project>/cutoff_<cutoff>/seed<k>/          # 重みあり版は cutoff_<cutoff>_posw/
  encoder.pt        # SetEncoder の state_dict
  general_head.pt   # 汎用（仮予測）ヘッドの state_dict
  scaler.json       # {"mean":[...], "std":[...]}
  config.json       # 再構築用メタ（d_model 等・特徴名・pretrain 設定）
```

### 下流からの読み込み

```python
from src.model import store

seeds = store.list_seeds("qtbase", "6.5.0")                 # 保存済み seed 一覧
encoder, general_head, scaler, config = store.load_pretrained("qtbase", "6.5.0", seeds[0])
# encoder / general_head は eval・凍結済み
```

## ディレクトリ構成

```
src/model/
  build_encoders.py   # エントリ：表から集合を作る → 事前学習 → seed分保存
  set_builder.py      # 集合（TSet）を作る
  set_transformer.py  # SetEncoder/Head/Scaler/pretrain/embed_sets/train_probe
  store.py            # save_pretrained/load_pretrained/list_seeds
  variant.py          # 版の種類（base ＝ 重みなし／posw ＝ 重みあり）の切り替え
```

## 主な設定（`src/common/settings.py`）
- `PROJECTS`：対象の 6 件と、それぞれの cutoff・評価する 5 版
- モデル：`D_MODEL=128 / N_LAYERS=2 / N_HEADS=4 / FFN_DIM=256 / DROPOUT=0.1`
- 事前学習：`PRETRAIN_EPOCHS=20 / PRETRAIN_LR=1e-3 / PRETRAIN_BATCH_SETS=16`
- 反復：`N_REPEATS=5`（奇数。`--n` で個数指定可）、`RANDOM_SEED=42`
- 目的変数：`reviewed_within_delta`（Δ=`REVIEW_HORIZON_DAYS=1` 日）

## 備考
- 全履歴の特徴の計算がいちばん重い。2026-10-18 からは特徴量の表（`python -m src.features.build_table`）を先に作り、事前学習はそれを読むだけ（表がなければ `ensure_table` が作る）。

## コードの情報から作る特徴量

`src/features/code/` に移しました。回し方と出力は [src/features/README.md](../features/README.md) の「コードの情報」にあります。
