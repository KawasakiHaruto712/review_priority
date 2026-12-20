# baseline_comparison 設計書（従来研究のモデルとの比べ）

2026-12-18 作成。決めた内容のすり合わせは 2026-12-18（本人判断）。

## 0. 位置づけ
- 修論の RQ1 で、本研究の予測モデル（事前学習した Set Transformer を評価日ごとに調整する形。`pretrained_encoders`・`lookback_window`）を、
  従来研究のモデルと比べる。比べ方は **2 × 2**（本人判断）：

  | | 従来の特徴量（15 個） | 今回の特徴量（79 個から選び直した一覧） |
  |---|---|---|
  | 従来研究のモデル | ① | ② |
  | 本研究のモデル（Set Transformer） | ③ | ④（`lookback_window` の重みあり版の結果） |

  - ① と ②・③ と ④ の差で特徴量の効果を、① と ③・② と ④ の差でモデルの効果を見る。
- 従来研究のモデルの候補（本人判断。あとで足すことはありうる）：
  - **Balanced Random Forest**（上中・伊原 2024。上中さんの修論 §4.1.3。imbalanced-learn の `BalancedRandomForestClassifier`）
  - Random Forest（Fan ら 2018）
  - XGBoost（Azeem ら 2020。その日のうちに応答があるかを予測しており、本研究の目的変数に最も近い）
- **本書の範囲（2026-12-18）：② のうち Balanced RF だけ**。発表（月曜）に間に合わせるため（本人判断）。
  ほかのモデル・① と ③・作り直しの頻度の違い（§3.3）は、決まったら本書に足す。
  ② と ④ を並べる比較の表は §8（2026-12-19 追加）。

## 1. そろえる条件
2 × 2 で変えるのはモデルと特徴量だけにして、それ以外は ④（`lookback_window`）と同じにする。

| 条件 | 中身 | ④ と同じにする方法 |
|---|---|---|
| 目的変数 | 計測点 t（その日の 0 時）に開いている Change が、t から Δ＝1 日以内に人にレビューされるか（`reviewed_within_delta`） | feature_table の表の `label` をそのまま使う |
| 評価日 | 各リポジトリの 5 版（`lookback_window/utils/constants.PROJECTS` の `versions`）それぞれの開発サイクル（前の版のリリース日〜その版のリリース日）の毎日 | `lookback_window.sweep.window_sweep.release_cycle` で同じサイクルを出す |
| 評価日に予測する Change | その日に開いている Change すべて（上限なし） | `feature_table.build.sets.day_sets_from_table` で、④ と同じ行を切り出す（`MAX_SET_SIZE` も ④ と同じ値を渡す） |
| 予測しない日 | その日の正例か負例が 0 件の日（`eval_single_class`） | ④ と同じ判定 |
| 指標 | AUC・平均適合率・しきい値 0.5 の適合率／再現率／F1・上位 k 件（k＝5・10・20・その日の正例数）・正規化順位・MRR・plug-in の F1 | `lookback_window/evaluation/metrics.compute_day_metrics` をそのまま呼ぶ |

## 2. 特徴量
- **今回の特徴量**：そのリポジトリの一覧 `pretrained_encoders/features/feature_set.model_features(project)`（2026-12-18 に記入した、選び直し後の 47〜51 個。本人判断）。
  ④ のエンコーダが読む一覧と同じ。
- 値は表のまま使う（Random Forest は値の大きさをそろえる必要がないので、標準化しない）。
- 値に NaN・無限大があれば止める（Balanced RF は扱えない。今の表には無い見込み）。
- 従来の 15 個（①・③）は本書の範囲の外。15 個のまま使うか、代わりの値が入る `recent_merge_rate` を外した 14 個にするかは未決（2026-12-18）。

## 3. 学習
### 3.1 学習データ（本人判断：評価日ごとに作り直す）
- 評価日 X ごとに、**そのリポジトリの最初の記録から X の前日（X − 1）までのすべてのレコード**で学習し直す。
  ポスターの「従来」の棒（Gerrit 導入から評価日まで）と同じ考え方。
  - X − 1 までにするのは ④ と同じ理由：t の記録のラベル（t から 1 日以内にレビューされたか）は、t ＋ 1 日の時点で決まる。X − 1 の記録のラベルは X の 0 時に決まるので使える。
    X の記録は予測する対象なので入れない。
- レコードは feature_table の 2 つの表をつなぐ：
  - 事前学習の表（`pretrain.npz`。データの始まり〜cutoff の版の公開日）のうち、**評価期間の表の始まりより前の日**の行
  - 評価期間の表（`eval.npz`）の行
  - 2 つの表は期間が重なる（例：qtbase は 2022-06-02〜2023-03-31）。重なる日は評価期間の表だけを使い、同じ (Change, t) を二重に入れない。
    どちらの表も同じコードで作った同じ (Change, t) の行なので、どちらを使っても値は同じ。
- ④ との違い：④ は、事前学習（cutoff まで）でエンコーダを作り、評価日ごとに直前 W 日でヘッドだけを学習し直す。
  ② は、評価日ごとに全期間でモデル全体を作り直す（従来研究の普通の使い方。本人判断）。
  この違い（直近に合わせる仕組みがあるか、学習に使う期間）も ② と ④ の差に含まれる。論文ではそれを書く。

### 3.2 モデルの設定
- `imblearn.ensemble.BalancedRandomForestClassifier` の**既定の設定**（imbalanced-learn 0.14：木 100 本・`sampling_strategy="all"`・`replacement=True`・`bootstrap=False`・`max_features="sqrt"`。
  木ごとに、正例・負例とも少数派（正例）の数だけ復元抽出して、同じ数にそろえたデータで木を作る）。
  上中さんの修論には設定が書かれていないので、道具の既定に従う。`random_state` だけ seed で決める。
  既定は 0.13 で変わった（0.12 以前は `sampling_strategy="auto"`・`replacement=False`・`bootstrap=True`）ので、
  版によって違うモデルにならないよう、木の数と上の 3 つはコードで明示して渡す（2026-12-18）。
- seed は **1 つ（0）**（本人判断。時間のため。12/03 の測定で精度のばらつきは日ごと ≫ seed）。`--seeds` で増やせる形にする。
- 並列：木を作るのに使うコアの数を `--n-jobs` で渡す。省いたときは環境変数 `OMP_NUM_THREADS`、それも無ければ CPU の数。
- 予測の値は `predict_proba` の正例の確率。

### 3.3 作り直しの頻度（今は毎日だけ）
- 今は**毎日**だけ作る（`--retrain daily`）。リリースの時期ごと・リリースごと・週ごとは、決まったら足す（12/18 に時間を見積もった：
  毎日は Balanced RF 1 seed で 6 件 40 時間前後、Random Forest は 10 日以上）。

## 4. 回し方
```
python3 -m src.analysis.preliminary_analysis.baseline_comparison.main --model brf --features selected --retrain daily [--project qtbase] [--seeds 0] [--n-jobs N] [--max-days N] [--overwrite]
python3 -m src.analysis.preliminary_analysis.baseline_comparison.main --mode report      # 比較の表（§8。保存済みの結果を読むだけ）
```
- `--mode` は `run`（既定。上の学習・予測）と `report`（§8）。
- `--project` を省くと 6 件（`lookback_window/utils/constants.PROJECTS`）を順に回す。並べたいときは `--project` で別々に起動する。
- `--max-days N`：各版の最初の N 日だけ回す（動きの確かめ用。出力先は本番と分ける：`.../_trial/...`）。
- 表が無いときは**作らずに止める**（作ると数時間かかるため。`feature_table.build` で作ってから回す）。
  表の指紋が今のコードと違うときは、`ensure_table` と同じく警告して続ける。
- 途中で止まっても続きから回せるようにする（§5）。1 日の学習・予測で例外が出たら、その日を `missing_reason = "error: <内容>"` として残し、止めずに次の日へ進む（ログにも出す）。

## 5. 出力
`data/analysis/preliminary_analysis/baseline_comparison/<model>/<features>/<retrain>/<project>/<version>/`
（例：`brf/selected/daily/qtbase/6.6.0/`）

| ファイル | 中身 |
|---|---|
| `predictions.csv.gz` | `lookback_window` と同じ列：`day, window, seed, change_id, y_true, score`。`window` は `all`（全期間） |
| `metrics.csv` | `lookback_window` と同じ列（`day, window, seed, n_pos_eval, n_neg_eval, n_pos_train, n_neg_train, missing, missing_reason, 各指標`）に、`fit_sec`（その日の学習の秒数）を足す |
| `run_meta.json` | モデル・設定（木の数などの既定値を実際の値で残す）・seed・特徴量の並び・使った 2 つの表の指紋（`*_meta.json` の `fingerprint.sha256`）・コードのコミット・道具の版・始めた時刻と終えた時刻・`complete`（版の全評価日が済んだか） |

- 続きから回す仕組み：評価日 1 日ごとに、`metrics.partial.csv` と `predictions.partial.csv.gz` に追記する。
  もう一度回すと、済んだ (日, seed) を飛ばす。版の全評価日が済んだら、`metrics.csv`・`predictions.csv.gz` に書き出して `partial` を消し、`run_meta.json` の `complete` を true にする。
  `complete` の版は飛ばす（`--overwrite` で作り直す）。
- `lookback_window` と同じ形なので、④ の結果と評価日・指標をそろえて並べられる。比べる表を作る部分は §8。

## 6. 気をつけること
- **plug-in の F1 と確率のずれ**：Balanced RF は木ごとに負例を減らして学習するので、確率は実際より正例寄りになる。plug-in の F1 は確率が当たっている前提の計算なので不利に働きうる。
  ④ の重みあり版も正例の重みで確率が正例寄りなので、条件は似ている。まず同じ指標で比べ、AUC・上位 k 件の指標も並べて見る。
- **時間**：qtbase の全期間（345 万行・51 列）で 1 回 約 45 秒（2026-12-18、M2 の Mac で 8 コア）。行数は評価日が進むほど増える。

## 7. テスト（tests/ は git の対象外。新しいテストは `git add -f` が要る）
- 学習データが X − 1 までで、X の行を含まないこと。2 つの表の重なる日を二重に入れないこと。
- 評価日に予測する行が `day_sets_from_table` の行と同じこと。
- 正例か負例が 0 件の日は `eval_single_class` で飛ばすこと。
- 途中で止めて回し直すと、済んだ日を飛ばして続きから回り、最後の結果が一度に回したときと同じになること。
- 1 日の例外で止まらず、その日を `error` として残すこと。

## 8. 比較の表（2026-12-19 追加）
「（案）」の付いたところは、本人に確かめてから決める。

### 8.1 狙い
- RQ1 の 2 × 2（§0）のうち、今あるのは ② と ④。② と ④ を**同じ評価日・同じ指標**で並べた表を、手で組み立てずに出す。
- ①・③ が出たら、行を足すだけで同じ表に並ぶ形にする（行は「モデル × 特徴量」で決まる）。
- 保存済みの結果を読むだけで、モデルは回さない（数秒〜数十秒）。

### 8.2 並べるもの（行）

| 行 | 読むもの |
|---|---|
| ② Balanced RF（今回の一覧・毎日作り直す） | `baseline_comparison/brf/selected/daily/<project>/<版>/metrics.csv`（`window = all`） |
| ④ Set Transformer（選んだ窓長） | `lookback_window/posw/<project>/<版>/metrics.csv`（`window =` 選んだ窓長のラベル） |
| （参考）④ の調整なし（汎用ヘッド） | 同じ `metrics.csv` の `window = general` |

- ④ の窓長は、精度の表（`concept_drift_detection`）と同じ決まりで選ぶ：手で書いた `WINDOW_DAYS_POSW` があればそれ、
  なければ `lookback_window/posw/report/selected_window.json`（`lookback_window --mode select` が、F1（plug-in）の平均が最良の窓長を書いたもの）。
  2026-12-19 の時点で `WINDOW_DAYS_POSW` はすべて None なので、`selected_window.json` を読む。
- **限界**：④ の窓長は同じ評価日の成績で選んでいるので、④ にわずかに有利。論文に限界として書く。
  確かめのため、CSV には 6 つの窓長すべての行も出す（どの窓長でも ② との差の向きが同じかを見られる）。Markdown には選んだ窓長の行だけ（案）。

### 8.3 そろえ方
- **日ごとの値**：④ は seed 5 つの中央値（`lookback_window` の要約表 §11.1 と同じ）。② は seed 1 つ（0）なので、その値（seed を増やしたら中央値）。
  - ④ は中央値を取るぶん、日ごとの値の揺れがやや小さい。12/03 の測定で seed のばらつきは日ごとのばらつきより十分小さいので、平均への影響は小さい見込み。
    確かめのため、CSV に「④ の seed 0 だけ」の行も出す（案）。
- **対象の日**：② と ④（選んだ窓長）の**両方で指標が出ている日だけ**（共通の日）。片方だけ欠けた日の数は、表の注に書く。
  参考の行（汎用ヘッド・ほかの窓長・seed 0 だけ）は、その行と ② の両方で出ている日で計算し、行ごとに日数を出す。
- **まとめ方**：全評価日を等重みにした平均 ± 標準偏差（`lookback_window` の要約表の `Ave` と同じ）。版ごとの値も CSV に出す。

### 8.4 指標
- 既定で 4 つ出す：**F1（plug-in）**（重みあり版の窓長を選んだ指標。主）・AUC・平均適合率（`map`）・recall@pos。
  `--metric` で 1 つに絞る、またはほかの指標（`metrics.metric_columns` のどれでも）を出せる。
- plug-in の F1 は確率のずれに左右される（§6）。AUC・平均適合率・recall@pos は順位だけで決まるので、確率のずれの影響を受けない。並べて読む。

### 8.5 日ごとの勝ち負け
- 共通の日ごとに ④ と ② の値を比べ、④ が上の日・② が上の日・同じ日の数と割合を出す
  （平均の差が少数の日に引っ張られていないかを見る。`lookback_window` の順位の集計 §11.3 と同じ考え）。
- 検定はしない（論文の方針。`paper-outline-decisions`）。

### 8.6 出力
`data/analysis/preliminary_analysis/baseline_comparison/report/`

| ファイル | 中身 |
|---|---|
| `compare_<metric>.csv` | 1 行 ＝（行の名前・リポジトリ・版または「全体」）。列：平均・標準偏差・日数・欠けた日数。参考の行（§8.2・§8.3）も入れる |
| `compare_<metric>.md` | 報告にそのまま貼れる表。行 ＝ ② ／ ④（選んだ窓長）／ ④ の調整なし、列 ＝ 6 リポジトリ。セル「平均 ± 標準偏差」、各列の最良を太字。下に、日数・各リポジトリの窓長・§8.2 の限界・§8.3 の seed の違いの注記 |
| `winloss_<metric>.csv`・`.md` | リポジトリごとに、④ が上の日・② が上の日・同じ日（数と %） |

- 結果が足りないリポジトリ・版（② の `run_meta.json` が `complete` でない、④ の `metrics.csv` が無い、窓長が選ばれていない）は、
  止めずにその列を空にして、ログと表の注で知らせる。結果のそろった分から先に表を出せるようにするため（日曜に順にそろう）。

### 8.7 図（案。月曜に間に合えば）
- リポジトリごとに、横軸 ＝ 評価日、縦軸 ＝ F1（plug-in）の折れ線（② と ④ の 2 本）。版の境目に縦の破線。
  どの時期に差が開くか・縮むかを見る（5 章の「精度が変わる時期」へつなぐ）。
- 日ごとの値は揺れが大きいので、7 日の移動平均で描くか、日ごとのまま描くかは本人に確かめる（案）。

### 8.8 テスト
- 共通の日だけで平均すること。④ は seed の中央値を取ること。
- 選んだ窓長を読む順（`WINDOW_DAYS_POSW` があればそちら、なければ `selected_window.json`）。
- 勝ち負けの数（同じ値は「同じ」に数える）。
- 足りない版・リポジトリがあっても止まらず、列を空にすること。
