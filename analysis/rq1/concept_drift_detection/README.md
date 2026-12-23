# concept_drift_detection

RQ1 **時期のずれ × 評価日の精度表：予測時点から離れた過去の期間にも、有用な Change はあるか**。

評価日ごとに、学習に使う窓（長さ W 日）を評価日から d 日ずつ過去へずらして線形ヘッドを貼り直し、
**行＝時期のずれ d（日。0 ＝ 直前）× 列＝評価日**の精度表を作ります（2026-12-22 に 2 つの軸を日単位へ改めた）。
凍結した事前学習エンコーダ（`src/model`。評価する版の 1 つ前のリリースで締めたもの）の上で probe だけを学習します。

- 評価日は周期の始まり 〜 リリースの前日の毎日。ずれは 0 〜 今回の周期の 2 倍 − 1 日。マスは 5 seed の中央値。
- 窓長 W は、重みあり版では窓長の調査（`lookback_window --mode select`）が選んだ値（`selected_window.json`）を読みます（`constants.WINDOW_DAYS_POSW` に手で書けばそちらが先）。
- 表は評価期間の表（`src/features`）を読みます。
- 考察の `concept_drift_cause`・`data_drift` は、この精度表を見て計算するマスを決めてから直します。それまでは計算の入口で止まります。
- 詳細仕様は `docs/design/concept_drift_detection.md` §17（git の外）。用語は **Change** で統一。

## 使い方

```bash
# 計算する（run は --variant が必須。posw ＝ 正例に重みを付けた版）
python -m analysis.rq1.concept_drift_detection.main --variant posw --gpu-share 1.0

# 1 件・1 版だけ
python -m analysis.rq1.concept_drift_detection.main --variant posw --project qtbase --version 6.10.0

# 保存済みの表をならす（R と mgcv が要る。基底の数は --k-day・--k-shift）
python -m analysis.rq1.concept_drift_detection.main --mode smooth

# 保存済みから図を描く（日ごとのマス・ならしたマス・ならした等高線）
python -m analysis.rq1.concept_drift_detection.main --mode plot
```

主なオプション：`--project`・`--version`（絞る）・`--metric`・`--vmin`・`--vmax`（図の色の範囲）・`--workers`（リポジトリを並べるプロセスの数）・`--gpu-share`（使う GPU の割合）。

`smooth` と `plot` が読むのは `seed_median.csv.gz` と `seed_median_meta.json` だけです。別の機械で計算したときは、この 2 つを取り込めば足ります。
AUC・recall@pos・F1（plug-in）のどれもならします。

- 式：**マスの値 ＝ 滑らかな面（評価日 × ずれ）＋ 評価日ごとのばらつき ＋ 残り**。図に描くのは面の高さだけです。
- 同じ評価日のマスは同じ Change で評価するので、難しい日は縦一列がそろって下がります。その分を「評価日ごとのばらつき」として分けます。
- 重みと曜日の項は入れません。ならす強さは fREML でデータから決めます。

## 出力

```
data/results/rq1/concept_drift_detection/          # 重みあり版は concept_drift_detection/posw/ の下
  <project>/set_transformer/<version>/
    tables/<metric>_{1cycle,2cycles}.csv             # 精度表（1 周期ぶん・2 周期ぶん）
    seed_median.csv.gz・seed_median_meta.json        # 図とならす処理の入力
    daily_metrics.csv.gz・daily_metrics_meta.json    # 評価日 × ずれ × seed の指標（distance = general は汎用ヘッド）
    smooth_<metric>.csv.gz・smooth_<metric>_meta.json # 面の高さと標準誤差・評価日ごとのばらつき、k の確かめ
    figures/                                         # 図
  <project>/probes/w<窓長>/cutoff_<cutoff>/seed<k>.npz # 保存した probe
```
