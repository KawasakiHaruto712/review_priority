# Collectors モジュール

データ収集機能を提供するモジュールです。OpenStackのGerritシステムからレビューデータを取得し、分析に必要な形式で保存します。

## 📁 ファイル構成

| ファイル | 説明 |
|---------|------|
| `openstack.py` | OpenStack Gerritからのデータ収集クラス |
| `release_collector.py` | リリース情報の収集機能（`releases_summary.csv` を出力） |
| `major_release_storage.py` | 公式のサイクル一覧から、サイクル単位の `major_releases_summary.csv` を生成（2026-10 改訂。下の「メジャーリリースの表」） |
| `release_tags_collector.py` | 正式版のタグから、OpenStack 以外（qtbase・qt-creator・mediawiki/core・qtdeclarative・go・TYPO3.CMS）の行を `major_releases_summary.csv` に書く |
| `main_branch_collector.py` | 本流の表 `main_branches.csv` を作る。今の本流は Gerrit の API（HEAD）、昔の本流は `src/common/collect_targets.py` の登録から（2026-10-15。下の「本流の表」） |
| `build_release_table.py` | 公式の情報から作る表を作り直す入口。区切りの表（上の 2 つ）と本流の表を順に作る（`python -m src.collectors.build_release_table`） |
| `change_contents/` | 収集済みの各版のファイルの中身を、git（`refs/changes/*`）で手元に揃える（2026-12-04 追加。[README](./change_contents/README.md)・設計書 `docs/design/change_contents.md`） |

## 🔧 主要機能

### OpenStackDataCollector (`openstack.py`)
- **Gerrit API連携**: OpenStackのGerritシステムからレビューデータを取得
- **Change収集**: コードレビューの詳細情報を収集
- **Commit収集**: 関連するコミット情報を取得
- **リトライ機能**: ネットワークエラー時の自動再試行
- **レート制限対応**: API制限を考慮した適切な間隔での取得

### ReleaseCollector (`release_collector.py`)
- **リリース情報取得**: OpenStackの各プロジェクトのリリース情報を収集
- **バージョン管理**: メジャーリリースの日程情報を管理
- **出力**: 全リリースを `releases_summary.csv`（列：`component, version, release_date, yaml_url`）に保存

### メジャーリリース抽出 (`major_release_storage.py`)
- **目的**: `releases_summary.csv` から**メジャーリリースだけを抽出**して `major_releases_summary.csv`（列：`project, version, release_date, yaml_url`）を生成する（分析側 `load_release_dates` が使う）。
- **背景**: この CSV は生成コードが残っていなかったため、`releases_summary.csv` から再生成できるようにする。
- **注記**: swift は版付け方式が異なる（`X.0.0` でなく `2.Y.0` で刻む）ため、swift だけ別ルールで抽出する。
- **入出力**: 入力 `data/raw/collected/releases_summary.csv` → 出力 `data/raw/collected/major_releases_summary.csv`（2026-12-21 まで `data/openstack_collected/`）。
- **注記（2026-10）**: 上の版番号で拾う方式は廃止する。理由と新しい作り方は次の「メジャーリリースの表」。

## 📅 メジャーリリースの表（`major_releases_summary.csv`、2026-10 改訂）

特徴量 `days_to_feature_release`（次の機能リリースまでの日数。旧名 `days_to_major_release`）と、分析期間の区切り（事前学習の締め・評価する版の期間）に使う表。
特徴量側の扱いは `docs/design/pretrained_encoders.md` §11.4。

### 旧方式の問題
版番号の形（nova 型は `X.0.0`、swift は `2.Y.0`）で、全リリースの一覧から区切りを拾っていた。
- 版の付け方が途中で変わっている（nova：`2011.2` → `2015.1.0` → `12.0.0`）。`X.0.0` だけを拾うので、2015-10-15 より前が抜けていた。
- swift は 2014-07-07 より前（`1.x`）が抜けていた。2020 年以前は 1 サイクルに `2.Y.0` が 2〜3 個あった。
- 表の最後が 2025-10-01 で、それより後のサイクルがなかった（releases リポジトリが 2025-12-18 の状態）。
- 元の一覧 `releases_summary.csv` の日付は「その版が releases リポジトリに書き込まれた日」を git の履歴から取っている。
  austin・bexar はまとめて登録した日（2018-02-21）になっていた（公式は 2010-10-21・2011-02-03）。

### 新しい作り方：サイクルを単位にする
OpenStack の公式のサイクル一覧（`releases_repo/data/series_status.yaml`）から、サイクル名とリリース日を読む。
版番号を解釈しないので、メジャー・マイナー・パッチを見分ける必要がない。

| 列 | 中身 |
|---|---|
| `project` | nova など |
| `series` | サイクル名（`yoga` など） |
| `version` | その project がそのサイクルで最初に出した正式版（rc・b・`-eom`・`-eol` などは除く）。例：nova yoga → `25.0.0`、nova kilo → `2015.1.0`、swift yoga → `2.29.0`。まだ出ていないサイクルは空 |
| `release_date` | `series_status.yaml` の `initial-release`（公式のサイクルのリリース日）。6 件共通。**swift もこの日付**（swift の版の日付ではない） |
| `status` | `released`（そのサイクルで正式版が出ている）／`planned`（まだ出ていない。日付は予定日） |
| `yaml_url` | そのサイクルの deliverables ファイルの URL（従来どおり） |

- 対象のサイクル：その project の deliverables ファイルが最初に現れたサイクルから、一覧にある最新のサイクル（予定のものを含む）まで。
  例：cinder は folsom から、keystone は essex から。
- **予定であることは `status` 列で持つ**。サイクル名には印を付けない（分析の設定は名前で行を引くため、名前が変わると見つからなくなる）。
  図や表に出すときは `gazpacho (planned)` のように表示する。
- 分析の設定（`PROJECTS` の cutoff・versions）と出力先の名前は、従来どおり版番号（`25.0.0`・`2.29.0` など）を使う。
  版番号で行を引き、日付は公式の日付を使う。
- 確認済み（2026-10-02、nova・swift）：nova の各サイクルの最初の正式版の日付は、cactus 以降すべて公式の日付と一致する。
  swift の正式版は公式の日付より 2〜3 週間早い。

### OpenStack 以外の行
`release_tags_collector.py` が同じ CSV に、正式版のタグから取った行を書く。対象は `collect_targets.RELEASE_TAG_TARGETS`
（2026-10-15 から qtbase・qt-creator・mediawiki/core・qtdeclarative・go・TYPO3.CMS の 6 件。版の単位は機能リリース。区切りの日はタグの日。`docs/design/project_selection.md` §5.2
「追記：区切りの日をタグから取る」）。対象のプロジェクトの行はすべて入れ替え、ほかの行と並びは変えない。
`MajorReleaseStorage.save()` も、作り直すときは OpenStack 以外の行を残す。
OpenStack 以外のプロジェクトの区切り（どのタグを機能リリースとみなすか）は、プロジェクトの選定のときに決める（`docs/design/project_selection.md` §5.2「追記：版の単位」）。
区切りが公開されているプロジェクトだけを使う。
表全体は `python -m src.collectors.build_release_table` で作り直せる（`major_release_storage` のあと `release_tags_collector` を流す）。
2026-10-14 より前の表（qtbase・qtcreator・libreoffice をタグから取り、qtbase を公開日に直したもの）は
`data/project_selection/old/release_dates_20261014/` にある。

### 手順（コードで作り、手で編集しない）
```bash
# 1. releases リポジトリを最新にする（git pull 1 回）
python -m src.collectors.release_collector
# 2. 表を作り直す
python -m src.collectors.major_release_storage
```
- releases リポジトリ（`releases_repo/`）と表は `data/raw/collected/` にある。`release_collector.py` の `__main__` もここを指す
  （2026-10 に `data/openstack` から直し、2026-12-21 に `data/openstack_collected` から今の場所に移した）。
- 作り直したときは、project ごとの行数・最初と最後のサイクル・planned の行をログに出す。

## 🌿 本流の表（`main_branches.csv`、2026-10-15 追加）
分析の特徴量「本流か否か」（`docs/design/pretrained_encoders.md` §12.2）に使う表。**手で書いた一覧を分析のコードに持たず、この表から引く**（再現性のため）。
置き場所は区切りの表の隣（`data/raw/collected/main_branches.csv`）。

**作り方**（`main_branch_collector.py`）
- 対象は区切りの表と同じ `collect_targets.RELEASE_TAG_TARGETS`（今は論文の 6 件）。
- **今の本流**：Gerrit の API `/projects/<名前>/HEAD`（既定のブランチ）で取る。1 本ずつ、リポジトリの間を 30 秒空ける。Qt は認証つき。
  - 出どころ：Gerrit の REST API の説明書の「Get HEAD」（https://gerrit-review.googlesource.com/Documentation/rest-api-projects.html#get-head）。
    "Retrieves for a project the name of the branch to which HEAD points." で、応答は `"refs/heads/master"` の形（2026-10-15 に本人が原文を確認）。
  - サーバ側のリポジトリの HEAD は、`git clone` したときに最初にチェックアウトされるブランチ（既定のブランチ）を決める。
    プロジェクトはこれに開発のブランチを選ぶので、今の本流とみなす（例：Qt の wiki "The default branch (the one that gets checked out on a new clone) is dev."）。
- **昔の本流**：API では取れないので、`collect_targets.GERRIT_PROJECTS` の各項目の `former_main_branches` に、出どころつきで書いておいたものを入れる。
  例：`"former_main_branches": [{"branch": "master", "until": "2021-11-29", "source": "<URL>", "note": "..."}]`。改名の日が分からないものは `until` を空にする。
- 列：`project, branch, kind, until, source, note, fetched_at`。`kind` は `current`（今の本流）か `former`（**昔の本流**）。
  分析は `current` も `former` も本流（1）として扱う。
- 作り直すときは、対象のリポジトリの行をすべて入れ替え、ほかの行は残す（区切りの表と同じ）。

**昔の本流の名前**（2026-10-15 時点。出どころの原文は `docs/design/pretrained_encoders.md` §12.2）

| project | 今の本流 | 昔の本流 | 改名の時期 | 出どころ |
|---|---|---|---|---|
| qtbase・qtdeclarative | `dev` | `master` | 2012-09-27 に告知。実際の日は未確認（2012 年末〜2013-09 の間） | https://lists.qt-project.org/pipermail/development/2012-September/006691.html |
| typo3_cms | `main` | `master` | 2021-11-29 | https://news.typo3.com/archive/typo3-core-development-to-change-branch-name |
| qtcreator・wikimedia_mediawiki_core・go | `master` | なし | ― | ― |

**手順**：区切りの表と一緒に `python -m src.collectors.build_release_table` で作る（通信は区切りの表の 6 回と本流の 6 回で 12 回、30 秒ずつ空けて約 6 分）。

## 📊 収集データ形式

### Changeデータ
```json
{
  "change_number": 12345,
  "id": "I1234567890abcdef",
  "subject": "Fix memory leak in nova compute",
  "status": "MERGED",
  "owner": {"name": "developer", "email": "dev@example.com"},
  "created": "2024-01-01T10:00:00Z",
  "updated": "2024-01-01T15:00:00Z",
  "messages": [...],
  "revisions": {...}
}
```

### Commitデータ
```json
{
  "commit": "abc123def456",
  "author": "Developer Name",
  "date": "2024-01-01T10:00:00Z",
  "message": "Fix bug in authentication",
  "files": [...]
}
```

## 🚀 使用方法

### 基本的な使用例

```python
from src.collectors.openstack import OpenStackDataCollector
from src.collectors.release_collector import ReleaseCollector

# データ収集の初期化
collector = OpenStackDataCollector()

# 特定期間のChangeデータを収集
changes = collector.collect_changes(
    start_date="2024-01-01",
    end_date="2024-01-31",
    project="nova"
)

# リリース情報の収集
release_collector = ReleaseCollector()
releases = release_collector.collect_release_data()
```

### 環境設定

```bash
# 必要な環境変数（.envファイル）
GERRIT_USERNAME=your_username
GERRIT_PASSWORD=your_password
```

## ⚡ パフォーマンス

- **並列処理**: 複数プロジェクトの同時収集
- **増分更新**: 前回収集以降の差分のみ取得
- **データ圧縮**: 大量データの効率的な保存

## 🔍 ログ出力

収集過程は詳細にログ出力されます：

```
2024-01-01 10:00:00 - INFO - Collecting changes for project: nova
2024-01-01 10:05:00 - INFO - Collected 150 changes
2024-01-01 10:05:00 - WARNING - Rate limit approaching, waiting...
```

## ⚠️ 注意事項

1. **API制限**: Gerrit APIのレート制限に注意
2. **大量データ**: 長期間のデータ収集は時間がかかります
3. **ネットワーク**: 安定したインターネット接続が必要
4. **認証**: 適切なGerritアカウントの設定が必要

## 📈 収集統計

収集完了後、以下の統計情報が出力されます：
- 収集対象期間
- 取得したChange数
- エラー件数
- 実行時間
