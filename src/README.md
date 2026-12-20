# src：部品（機能ごと）

分析（`analysis/`）が使う部品を、機能ごとに置いています。分析ごとの処理は `analysis/` の側に置きます。
2026-12-21 の構成の一新で、今の形になりました（前の `config/`・`utils/`・`preprocessing/`・`analysis/` はなくなりました）。

```
src/
  collectors/     収集（Gerrit の Change・リリース・本流の一覧・版ごとのファイルの中身・リポジトリの選定）
  features/       特徴量と目的変数の計算、表を作る、表の指紋、特徴量の選び直し
    code/         コードの情報（Lizard による複雑度など）
    extra/        追加した特徴量
  model/          Set Transformer・事前学習・保存と読み込み・版の種類（重みあり／なし）
  common/         パス・設定・ボットの判定・データの読み込み・図のフォント・並列
```

| フォルダ | 説明 |
|---|---|
| [collectors/](collectors/README.md) | 収集。版ごとのファイルの中身は [collectors/change_contents/](collectors/change_contents/README.md) |
| [features/](features/README.md) | 特徴量・目的変数・表（事前学習の表と評価期間の表）・指紋・選び直し |
| [model/](model/README.md) | Set Transformer と事前学習。エンコーダは `data/models/` に置く |
| [common/](common/README.md) | パス（`path.py`）・分析の設定（`settings.py`）・収集の対象（`collect_targets.py`）・ボットの判定など |

## データの流れ

```
collectors      → data/raw/collected（Change・リリース）・data/raw/change_contents（版ごとのファイルの中身）
features/code   → data/tables/code_features（コードの情報）
features        → data/tables/features（事前学習の表・評価期間の表）・data/tables/selection（特徴量の選び直し）
model           → data/models（事前学習したエンコーダ）
analysis/...    → data/results/<段>/<分析>（分析の出力）
```

回す順と入口のコマンドは、いちばん上の [README.md](../README.md) の「回す順」にあります。

## 決まり

- `src/` の部品は、分析（`analysis/`）を import しない形を基本にしています。例外は 1 か所で、`features/fingerprint.py` の `eval_range` が、評価期間の表の始まりを下流と同じ式で出すために、`lookback_window` と `concept_drift_detection` の部品を関数の中で import します。
- データの置き場所は `common/path.py` の `RAW_DIR`・`TABLES_DIR`・`MODELS_DIR`・`RESULTS_DIR` を使い、ほかの場所で組み立てません。
- 設計書は `docs/design/<名前>.md`（git の外）にあります。コードのコメントの「design.md §2.5」のような参照はそちらのことです。
