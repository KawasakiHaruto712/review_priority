# release_best_size

RQ2 **リリースごとに適した日数 N：学習に適した期間の長さは、開発状況（リリースと評価時期）によって異なるか**。

窓長の調査（`lookback_window`）で全体として選んだ N に対して、**リリース × 評価時期（初期・中期・後期）ごとに最も精度が高い N** を出し、
5 リリースで同じになるか・全体で選んだ N と一致するかを数えます。

- **ほかの分析の出力ファイルを読むだけ**で、モデルは回しません（数分）。読むもの：
  - `lookback_window` の評価日 × N × seed の指標（`metrics.csv`）・4.1 の要約表（`summary_f1_plugin.csv`。版の一覧もここから読む）・選んだ N（`selected_window.json`）
  - `concept_drift_detection` の `daily_metrics.csv.gz`（評価日 → 評価時期の対応）
- 指標は F1 値（plug-in。`f1_plugin`）。日ごとの値は 5 seed の中央値、マスの値は日の平均。同点は標準偏差が小さい方、それでも同じなら N の短い順。
- 2026-12-21：特徴空間による選び方（`feature_space_window` の出力を読む側）は、その分析を消したので外し、時間による選び方だけにした。
- 詳細仕様は `docs/design/release_best_size.md`（git の外）。

## 使い方

```bash
# 省略すると重みあり版（posw）
python -m analysis.rq2.release_best_size.main --variant posw
```

## 出力

```
data/results/rq2/release_best_size/posw/
  best_size.csv           # リポジトリ × 版 × 評価時期ごとの N 別の平均・標準偏差・日数と、最良の N・選んだ N との差
  best_size.md            # 人が読む表（選んだ N と違うマスは太字）
  best_size_table.tex     # 論文用の表
  summary.json・summary.md # 本文用の集計（5 リリースで最良の N がすべて同じだった数など）
```
