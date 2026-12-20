# data_drift

考察 **特徴量別の分布：精度が変わった時期に、特徴量の分布はずれていたか（データのずれ）**。

RQ1 の精度表（`concept_drift_detection`）と同じ評価日 × 行（時期のずれ d）ごとに、
**評価日の Change の集合**と**その行の学習の窓の Change** の分布を、特徴量ごとに比べます。

- 比べ方：特徴量ごとにマン–ホイットニーの U 検定とクリフの δ（有意水準 0.05。多重比較の補正はしない）。群は全体・正例どうし・負例どうしの 3 つ。
- 表は評価期間の表（`src/features`）を読み、窓長などの区切りは `concept_drift_detection` の設定を使います。モデルは回しません（CPU だけ）。
- 2026-12-21：特徴空間上の距離（`--kind feature_distance`）と、時間と比べる折れ線（`--mode compare`）は、読む先の分析を消したので一緒に消した。
- 詳細仕様は `docs/design/data_drift.md`（git の外）。用語は **Change** で統一。

## 使い方

```bash
# 回す（run は --variant が必須）
python3 -m analysis.discussion.data_drift.main --variant posw

# 保存済みから図だけ描き直す（省略すると重みあり版）
python3 -m analysis.discussion.data_drift.main --mode plot

# 個別のセルの図も描く
python3 -m analysis.discussion.data_drift.main --mode plot --cells d0-p2 d1-p2
```

主なオプション：`--project`・`--versions`（絞る）・`--groups`（描く群）・`--workers`（リポジトリを並べるプロセスの数）。

## 出力

```
data/results/discussion/data_drift/                 # 重みあり版は data_drift/posw/ の下
  time_distance/<project>/<version>/
    daily.csv.gz       # 評価日 × 行 × 特徴量 × 群の δ と p 値
    cells.csv          # セル（行 × 評価時期）ごとにまとめたもの
    class_counts.csv   # 評価日 × 行ごとの正例・負例の数
  time_distance/<project>/run_meta.json   # 版ごとの窓長・刻み・行の数と、表の指紋
```
