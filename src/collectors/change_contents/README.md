# change_contents

収集済みの各版（パッチセット）の**ファイルの中身**を、git で手元に揃える。
コードの情報から作る特徴量（コードの塊・複雑度・ネストの深さ・メソッドの追加／削除／変更）の材料になる。
**特徴量は作らない**（定義は [pretrained_encoders/design.md](../../analysis/preliminary_analysis/pretrained_encoders/design.md) §13 の担当）。

- 詳しい仕様は [design.md](./design.md)。用語は **Change**（版＝パッチセット 1 つ）。
- 取る版は、**収集済みの JSON（`data/openstack_collected/<リポジトリ>/changes/`）にある版だけ**（6 件で約 173 万本。全件。標本はとらない）。
- 取り方は git だけ。Gerrit が版ごとに作る ref（`refs/changes/<下 2 桁>/<Change の番号>/<版の番号>`）を、同じ名前のまま手元のベアリポジトリに置く。

## 前提

- git 2.33 以上（軽い整理で `git repack --geometric` を使う）。
- Qt の 3 件（qtbase・qtcreator・qtdeclarative）はログインが要る。`.env` に `QT_GERRIT_USERNAME`・`QT_GERRIT_PASSWORD`。
  パスワードは環境変数でだけ git に渡し、コマンドの引数・ログ・記録には出さない。本人のメールアドレス（`CONTACT`）は送らない。
- 空きの容量：全体で 15〜35 GB を使う見込み（design.md §6）。空きが 10 GB（`MIN_FREE_GB`）を下回りそうなら、そのリポジトリは始めずに記録する。

## 使い方

```bash
# 1. 取る一覧と件数だけ（外部へは git ls-remote をリポジトリごとに 1 回。clone はしない）
python -m src.collectors.change_contents.main --out <出力先> --repos typo3_cms --plan-only

# 2. 取る（6 件すべて。--repos で絞れる）
python -m src.collectors.change_contents.main --out <出力先>

# 3. 確かめだけ（外部へのアクセスなし）
python -m src.collectors.change_contents.main --out <出力先> --verify-only
```

- `--out`：出力先のフォルダ（必須）。置き場所は git に書かず、ここで渡す。
- `--repos`：対象（既定は 6 件。`qtbase qtcreator qtdeclarative wikimedia_mediawiki_core go typo3_cms`）。
- `--src`：収集済みの JSON の場所（既定 `data/openstack_collected`）。
- `--workers`：JSON を読むプロセスの数（リポジトリごと。既定 3）。
- 止まったり失敗したりしても、**同じコマンドをもう一度動かせば続きから取る**（手元にある ref は取らない）。
- 本番の前に、小さいリポジトリ（typo3_cms か go）で試して、1 かたまりの秒数と大きさを測る（design.md §6）。

## 出力

```
<出力先>/
  <リポジトリ>.git/            # ベアリポジトリ（版の ref を refs/changes/… に持つ）
  targets_<リポジトリ>.csv      # 取る版の一覧（Change の番号・版の番号・ref・SHA・1 番目の親・作成日時・ref の形が正しいか）
  ls_remote_<リポジトリ>.tsv    # 実行の最初に取った Gerrit の版の ref の一覧
  fetch_log.csv                # 問い合わせ（clone・ls-remote・fetch・待っている間の確かめ）と軽い整理の記録
  fetch_failures.csv           # 取れなかった ref と理由（追記）
  missing.csv                  # 確かめの結果、取れなかった版と理由
  summary.json                 # リポジトリごとの件数・状態・大きさ
  logs/                        # 実行のログ
```

- **記録には出力先からの相対パスだけを書く**。出力先のフォルダごと別の機械へ写せば、そのまま特徴量の作成に使える。
- `missing.csv` の理由：`ref が版の ref の形でない`・`Gerrit に無い`・`取れない: <git のエラーの末尾>`・`SHA が違う`・`親が JSON に無い`・`親が無い`。
  表の全行が「取れた」か「取れない（理由つき）」のどちらかになる。
- `summary.json` の `status`：`planned`（--plan-only）・`done`・`verified`（--verify-only）・`skipped_disk`（空きが足りない）・
  `skipped_lock`（印のファイルがある）・`ls_remote_failed`・`clone_failed`・`error`。

## 外部へのアクセスと失敗の扱い（design.md §3.3・§3.4）

- 取得先は 4 か所（Qt・Wikimedia・Go・TYPO3）。4 か所は並べて回し、**Qt の 3 件は順番に回す**。
- 取得先ごとに、**1 回の問い合わせが終わってから 30 秒空けて**次を送る。1 回の fetch で 1,000 本。
- 失敗の種類ごとに扱いを分ける（前の収集のコード `change_collector.py` の考え方）。

| 失敗の種類 | 扱い |
|---|---|
| 通信できない | 先へ進まない。60 秒ごとに `git ls-remote <URL> HEAD` で確かめ、戻ったら同じかたまりを取り直す（戻った後の失敗は 3 回まで）。12 時間戻らなければ記録して次へ |
| 混んでいる（429・503） | 5 分待って同じかたまりを取り直す（3 回まで）。それでも失敗なら下と同じ |
| 転送の途中で切れた（curl 92・18、early EOF など。2026-12-04 追加） | 5 分待って同じもの（clone・かたまり）を取り直す（3 回まで）。それでも失敗なら下と同じ（clone ならそのリポジトリを記録して飛ばす） |
| 時間切れ（30 分）・そのほか | かたまりを半分ずつに割ってすぐ取り直す。1 本でも取れない ref だけを記録する |

- 全部を 1 周したあと、取れなかった ref を 5 分空けて 100 本ずつ取り直す（2 回まで）。
- 待った時間はパソコンが起きていた時間で測る。Mac が眠っても「通信できない」として待つだけで、先へは進まない。
- 20 かたまりごとに軽い整理（`git pack-refs --all`・`git repack -d --geometric=2`）を行い、最後に `git gc` を 1 回行う（どちらも空きが足りなければ飛ばして記録する）。

## 同時に動かさない

リポジトリごとに `<出力先>/<リポジトリ>.lock` を置き、あれば始めない（`summary.json` に `skipped_lock`）。
前の実行が途中で落ちて印が残ったときは、動いていないことを確かめてから手で消す。

## ファイル

| ファイル | 役割 |
|---|---|
| `main.py` | 入口。取得先ごとの並列・1 リポジトリの流れ（一覧 → ls-remote → 空きの確認 → clone → 取得 → 確かめ → 片づけ） |
| `targets.py` | 収集済みの JSON から取る版の一覧を作る |
| `git_ops.py` | git の呼び出し（認証の環境変数・伏せ字・時間の上限・失敗の種類の見分け） |
| `fetcher.py` | 1,000 本ずつの取得・30 秒の間隔・失敗の扱い・取り直し・軽い整理 |
| `ledger.py` | 記録のファイルの書き出しと、再開のときの読み込み・印のファイル |
| `config.py` | 取得先の URL・ログインの要否・定数 |
| `automerge.py` | （2026-12-08 追加）Auto Merge 側の入口。表 → 取得 → 組み立てと確かめ・失敗の扱い・再開 |
| `automerge_targets.py` | （同）親が 2 つの版の、取るファイルの表（design.md §9.2） |
| `automerge_client.py` | （同）Gerrit の Get Diff の問い合わせ（間隔・ログイン・失敗の種類の見分け） |
| `automerge_build.py` | （同）Auto Merge 側の組み立て・木と ref・答えの保存（design.md §9.4・§9.5） |

## マージの版の Auto Merge 側（design.md §9。2026-12-08 追加）

親が 2 つの版（マージ）の「変更前」は Gerrit の Auto Merge。git の版の ref には無いので、**Gerrit の REST の Get Diff で 1 ファイルずつ取り**、
手元で Auto Merge の木を組み立てて `automerge_<リポジトリ>.git` の `refs/automerge/<下 2 桁>/<Change の番号>/<版の番号>` に置く。

```bash
# 1. 取るファイルの表と件数だけ（外部へのアクセスなし）
python -m src.collectors.change_contents.automerge --out <出力先> --plan-only

# 2. 試し：リポジトリごとに数十ファイルだけ取り、組み立てて確かめる
python -m src.collectors.change_contents.automerge --out <出力先> --repos go --limit 30

# 3. 取る（6 件。止まっても同じコマンドで続きから）
python -m src.collectors.change_contents.automerge --out <出力先>

# 4. 組み立てと確かめだけ（外部へのアクセスなし）
python -m src.collectors.change_contents.automerge --out <出力先> --verify-only
```

- `<出力先>` は上の収集と同じ（`<リポジトリ>.git` があること）。収集した版のリポジトリには書き込まない（`automerge_<リポジトリ>.git` から代わりの置き場として読むだけ）。
- 間隔は 1 回ごとに 1 秒、Wikimedia だけ 8 秒（`src/utils/constants.py` の `GERRIT_PROJECTS`）。取得先どうしは並べ、Qt の 3 件は順番に回す。
- 取るのは約 3.8 万ファイル。全体で 1 日強（Wikimedia で決まる）。
- 出力：`automerge_targets_<リポジトリ>.csv`（表）・`automerge_raw_<リポジトリ>.jsonl.gz`（Gerrit の答え）・`automerge_log.csv`（問い合わせごと）・
  `automerge_failures.csv`（失敗の追記）・`automerge_missing.csv`（作れない版と理由）・`summary.json` の `automerge` の項目。

## テスト

```bash
python -m pytest tests/collectors/test_change_contents.py
python -m pytest tests/collectors/test_change_contents_automerge.py   # Auto Merge 側（2026-12-08 追加）
```

外部へのアクセスはしない。git を使うテストは、テストの中で作る手元のリポジトリ（Gerrit と同じ形の ref を持つ）を取得先にする。
