# concept_drift_detection

RQ1 **時期のずれ × 評価時期の精度表：予測時点から離れた過去の期間にも、有用な Change はあるか**。

評価日ごとに、学習に使う窓（長さ W 日）を評価日から d 段ずつ過去へずらして線形ヘッドを貼り直し、
**行＝時期のずれ d（d0 ＝ 直前）× 列＝評価時期 p（リリースのサイクルの中の位置）**の精度表を作ります。
凍結した事前学習エンコーダ（`src/model`）の上で probe だけを学習するので、日ごとに回せます。

- 窓長 W は、重みあり版では窓長の調査（`lookback_window --mode select`）が選んだ値（`selected_window.json`）を読みます（`constants.WINDOW_DAYS_POSW` に手で書けばそちらが先）。
- 表は評価期間の表（`src/features`）を読みます。
- ここで保存する probe と日ごとの指標（`daily_metrics.csv.gz`）は、考察の `data_drift`・`concept_drift_cause` と RQ2 の `release_best_size` が読みます。
- 詳細仕様は `docs/design/concept_drift_detection.md`（git の外）。用語は **Change** で統一。

## 使い方

```bash
# 回す（run は --variant が必須。posw ＝ 正例に重みを付けた版）
python -m analysis.rq1.concept_drift_detection.main --variant posw --gpu-share 1.0

# 1 件・1 版だけ
python -m analysis.rq1.concept_drift_detection.main --variant posw --project qtbase --version 6.10.0

# 保存済みから図だけ描き直す
python -m analysis.rq1.concept_drift_detection.main --mode plot
```

主なオプション：`--project`・`--version`（絞る）・`--workers`（リポジトリを並べるプロセスの数）・`--gpu-share`（使う GPU の割合）。

## 出力

```
data/results/rq1/concept_drift_detection/          # 重みあり版は concept_drift_detection/posw/ の下
  <project>/set_transformer/<version>/
    {probe,general,diff}/<metric>/                   # 精度表（drift_matrix.csv）と図
    daily_metrics.csv.gz                             # 評価日 × 行 × seed の指標
  <project>/probes/w<窓長>/seed<k>.npz                # 保存した probe（寄与度の分析が使う）
```
