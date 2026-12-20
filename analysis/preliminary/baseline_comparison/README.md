# baseline_comparison

事前分析 **従来研究のモデルとの比べ：開発状況を考慮した特徴量とモデル（Set Transformer）は、予測にどの程度寄与するか**。

従来研究のモデルを、窓長の調査（`lookback_window`）と**同じ評価日・同じ行・同じ指標**で回し、Set Transformer の結果と並べます。

- 今のモデルは Balanced Random Forest（上中・伊原 2024）だけ（`--model brf`）。評価日ごとに、それより前の全期間で作り直す（`--retrain daily`）。seed は 1 つ。
- 特徴量は、そのリポジトリの選び直し後の一覧（`--features selected`。`src/features/feature_set.py`）。
- 表は評価期間の表（`src/features`）を読みます。
- 詳細仕様は `docs/design/baseline_comparison.md`（git の外）。用語は **Change** で統一。

## 使い方

```bash
# 回す（6 件を順に。済んだ版は飛ばす）
python3 -m analysis.preliminary.baseline_comparison.main --model brf --features selected --retrain daily

# 動きの確かめ：1 件・各版の最初の 3 日だけ（出力は _trial/ の下）
python3 -m analysis.preliminary.baseline_comparison.main --project go --max-days 3

# Set Transformer（窓長の調査の重みあり版）と並べた表と図（保存済みを読むだけ）
python3 -m analysis.preliminary.baseline_comparison.main --mode report
```

主なオプション：`--project`（1 件だけ）・`--seeds`・`--n-jobs`（木を作るコアの数）・`--overwrite`（済んだ版も作り直す）・
`--metric`（report の指標。既定 `f1_plugin auc map recall@pos`）・`--smooth`（report の図の移動平均の日数）。

## 出力

```
data/results/preliminary/baseline_comparison/
  <model>/<features>/<retrain>/<project>/<version>/   # 評価日ごとの指標（metrics.csv）など
  report/                                             # Set Transformer と並べた表と図
  _trial/                                             # --max-days で回したもの
```
