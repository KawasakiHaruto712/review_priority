# release_best_size

RQ2 **評価日ごとに適した日数 N：学習に適した期間の長さは、開発状況によって異なるか**。

窓長の調査（`lookback_window`）の結果から、**評価日ごとに 6 通りの N のどれが 1 位だったか**を、周期の中の位置と一緒に出します
（2026-12-22 に、3 つの評価時期ごとの最良の N から改めた）。

- **ほかの分析の出力ファイルを読むだけ**で、モデルは回しません。読むもの：
  - `lookback_window` の評価日 × N × seed の指標（`metrics.csv`）・要約表（`summary_f1_plugin.csv`。版の一覧）・選んだ代表の N（`selected_window.json`）
  - リリースの日の表（周期の始まりと終わり）
- 指標は F1 値（plug-in。`f1_plugin`）。日ごとの値は 5 seed の中央値。6 通りの値がそろう日だけで 1 位を決め、同着は両方に数える。
- 上がり幅 ＝ その日の最良の N の値 − 代表の N の値。その日の結果を見て選ぶので、運用では選べない上限。
- 偶然と比べる基準（`chance.py`）は参考程度に扱う。
- 位置ごとのまとめと図は、まとめ方を決めてから作る。
- 詳細仕様は `docs/design/release_best_size.md` §12（git の外）。

## 使い方

```bash
# 省略すると重みあり版（posw）
python -m analysis.rq2.release_best_size.main --variant posw
```

## 出力

```
data/results/rq2/release_best_size/posw/
  daily.csv     # 版・評価日・位置 u・6 通りの N の値・1 位・最下位・代表の N・上がり幅
  summary.csv   # 版ごと・リポジトリごと・全体の、1 位（最下位）になった日数と上がり幅
  chance.csv    # 偶然と比べた結果（版ごと・リポジトリごと・全体）
  summary.md    # 人が読む集計
```
