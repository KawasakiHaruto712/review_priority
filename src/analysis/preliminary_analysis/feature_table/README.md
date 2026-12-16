# feature_table

候補の特徴量 79 個（既存の 15 個 ＋ 新しい 52 個 ＋ コードの情報の 12 個。コードの 12 個は 2026-12-16 追加）を、6 件のリポジトリの事前学習の区間で計算して**表として書き出し**（`build/`）、
その表を読んで**相関の強い特徴量を落とす**（`selection/`）ためのディレクトリ。

- 表は、相関で絞ったあとも事前学習・lookback_window・concept_drift_detection・concept_drift_cause が共通に読めるように、どの段階にも属さない場所に置く。
- 特徴量やレコードを計算するコードは `pretrained_encoders` のものをそのまま呼ぶ（値は事前学習の計算と完全に同じ）。
- 詳細仕様は [design.md](./design.md)。特徴量そのものの定義と、値が出せないときの代わりの値は [pretrained_encoders/design.md](../pretrained_encoders/design.md) §11・§13。用語は **Change**（Gerrit）で統一。

## 使い方

```bash
# 1. 表を作る（データを読む。6 件で数時間。1 件で失敗しても止めずに次へ進み、最後に失敗したものを出す）
python3 -m src.analysis.preliminary_analysis.feature_table.build

# 1 件だけ作る（時間とメモリを先に確かめるときなど）
python3 -m src.analysis.preliminary_analysis.feature_table.build qtbase

# 2. 相関で絞る（表を読むだけ。数分。どれかの表がなければ止める）
python3 -m src.analysis.preliminary_analysis.feature_table.selection
```

project を指定しなければ、`pretrained_encoders/utils/constants.py` の `PROJECTS`（6 件）を回す。

## 表（`build/`。design.md §2）

- **期間**：事前学習の区間（データの始まり 〜 cutoff の版の公開日。`build_encoders` と同じ）。評価期間は今は入れない。
- **行**：事前学習と同じレコード（0 時のレコードと、日の途中で Open になったレコード）。(t, 番号) の昇順。
- **列**：

| 列 | 型 | 中身 |
|---|---|---|
| `change_id` | int64 | チケットの番号 |
| `t`・`created`・`decision_time`・`open_until` | datetime64[us] | 予測の時点・作成・最後に閉じた時刻・t を含む Open の期間の終わり（ないものは NaT） |
| `label` | float64 | 正解ラベル（t から 1 日以内に人のレビューが付くか） |
| `features` | float64（行数 × 79） | 並びは `feature_names`（既存 15 → チケット自身 13 → 開発状況 22 → 待っている間 17 → コードの情報 12） |
| `filled` | bool（行数 × 20） | 並びは `filled_names`。値が出せずに代わりの値を入れたら True。**モデルには入れない**（相関で絞るときの帳簿と、論文に書く割合のため） |

- コードの情報の 12 個は、版ごとの表（`data/analysis/preliminary_analysis/code_features/<repo>/shards/`）から、t の時点で最新の版の値を引く。
  最新の版の中身が取れないレコードは表に入れず、数を `<期間>_meta.json` の `result.code_unavailable_records` に残す（design.md §2.2）。
  版ごとの表が 100 分そろっていない・`error` の版があるときは、表を作らずに止まる。

- 形式は numpy の npz（圧縮なし）、精度は float64。作るときはレコードを溜めず、数値の配列のかたまりへ詰めながら作る（メモリ 16 GB で qtbase の約 337 万件を扱うため）。

### 出力

```
data/analysis/preliminary_analysis/feature_table/table/<project>/
  pretrain.npz         # 表
  pretrain_meta.json   # 作った条件（コードのコミット・定数・入力のハッシュ・行数・代わりの値の件数・かかった時間）
```

### 読み込み

```python
from src.analysis.preliminary_analysis.feature_table.build import load_table

tab = load_table("qtbase")                                          # 79 個すべて
tab = load_table("qtbase", features=["lines_added", "dir_count"])   # 列を選ぶ（並びは指定どおり）
tab["features"], tab["feature_names"], tab["filled"], tab["t"], tab["label"]
```

集合（その日に Open なチケット）は、`t` の日付で行をまとめれば事前学習と同じに作れる。

## 特徴量の選び直し（`selection/`。design.md §3.5。2026-12-16 から）

79 個から、**リポジトリごと**に次の順で外す。6 件をまとめる決まり（過半数 k・平均・割合 2/3 の `ratio`）は使わない。

1. **代わりの値が 1 件でも入る特徴量**：事前学習の表と評価期間の表の両方の印（`filled`）で数える。出典のある代わりの値でも外す。
   コードの情報の平均・最大の 4 個（`complexity_mean`・`complexity_max`・`nesting_depth_mean`・`nesting_depth_max`）も、6 件とも外す。
   読めるファイルが 0 個の版では値が決まらず 0 を入れているため（印の列が無いので `constants.UNDEFINED_WITHOUT_CODE` の一覧で外す。2026-12-17）。
2. **値が一定の列**：事前学習の表で値が 1 種類しかない列（AutoSpearman どおり）。
3. **相関**：残った候補だけで、事前学習の表の全レコードから Spearman の順位相関を出し、|ρ| ≥ 0.7 の組に
   **AutoSpearman の 1 段目**（Jiarpakdee ら 2018）を当てる。強い組から順に、組の外の特徴量との |ρ| の平均が小さい方を残し、大きい方を落とす。
   VIF の 2 段目は使わない（前例 Khatoonabadi 2024）。

残った一覧は `pretrained_encoders/features/feature_set.py` にリポジトリごとに書く（実行の後に照らし合わせてから）。

### 出力

```
data/analysis/preliminary_analysis/feature_table/selection/
  corr_<project>.csv      # そのリポジトリの候補（1・2 の後）どうしの順位相関行列
  pairs_<project>.csv     # そのリポジトリの |ρ| ≥ 0.7 の組と、それぞれの「組の外との |ρ| の平均」
  steps_<project>.csv     # AutoSpearman の手順の記録（組・ρ・それぞれの「組の外との平均」・残した方と落とした方）
  selected.csv            # リポジトリ × 79 個ごとに、残るか（kept）・落ちた理由（filled／undefined／constant／correlation）・どれとの組で落ちたか
  feature_summary.csv     # リポジトリ × 79 個ごとの、代わりの値を入れた割合（事前学習・評価期間）と 0 でない値の割合
  selection_meta.json     # 使った 2 つの表の作った条件と、閾値・残った数・読めるファイルが 0 個の版の数（no_code_versions）
```

## ディレクトリ構成

```
feature_table/
  design.md            # 設計書
  constants.py         # 置き場所・79 個と 20 個の並び・閾値
  build/
    table.py           # build_arrays（表の配列を作る）, save_table, load_table, build_meta, build_project
    __main__.py        # 表を作るエントリ
  selection/
    autospearman.py    # spearman_matrix, strong_pairs, other_mean, auto_spearman（1 件のリポジトリの 1 段目）
    run.py             # 2 つの表を読み、リポジトリごとに選び直して結果を書く（select_project）
    __main__.py        # 選び直しのエントリ
```

## 後回しにしていること（design.md §2.7）

- 事前学習（`build_encoders`）が表を読むようにする部分（相関で特徴量が絞られた後に作る）。そのときに、`pretrain_meta.json` の条件が今のコード・データと合うかを照合する処理も作る。
- 評価期間の表。

## テスト

`tests/analysis/preliminary_analysis/feature_table/`（通信なし・小さな作り物のデータ）。表の値がその場で計算した値と float64 で完全に一致すること、
AutoSpearman の手順を手計算と比べることなどを確かめる。`tests/` は git の対象外なので、新しいテストは `git add -f` が要る。

```bash
python3 -m pytest -q tests/analysis/preliminary_analysis/feature_table
```
