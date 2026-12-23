"""サイクル境界・評価日・レコード生成範囲の逆算（design.md §17.3, §17.4。2026-12-22 に日単位へ改めた）。

学習は「評価日ごとに貼り直す日次スライド」なので、**学習期間は日付範囲で直接切り出す**。

- `target_cycles`      : 対象リリース R と直前リリースのサイクル境界
- `cycle_days`         : 対象サイクルの長さ L_v（日）
- `evaluation_days`    : 評価日 [cs, ce − 1] の L_v 日（§17.3）
- `record_start_daily` : レコード生成の開始日を「最も古い学習の日 − 余裕」で逆算（§17.4）
- `previous_releases`  : R より前のリリースの日（図のリリースの境目の線。§17.6）

下の `position_of_days`・`fraction_step`・`position_by_fraction`・`record_start_fraction`・`record_start` は
3 × 3・N_v × N_v の割り付けで、考察の 2 つの分析だけが使う（constants の「考察の分析だけが使う設定」）。精度表では使わない。
境界は 0 時に揃える（`BIN_DAY_ALIGNED`）。リリース日程は `_drop_release_anomalies` で異常エントリを除外。
"""
from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd

from src.common.data_loader import _drop_release_anomalies


def _midnight(dt: datetime) -> datetime:
    """最も近い 0 時に丸める（12 時以降は翌日 0 時）。"""
    base = datetime(dt.year, dt.month, dt.day)
    return base + timedelta(days=1) if dt.hour >= 12 else base


def _cleaned_release_dates(rel_df: pd.DataFrame, project: str) -> list[pd.Timestamp]:
    """プロジェクトの（異常除外済み）リリース日を昇順で返す。"""
    pdf = _drop_release_anomalies(rel_df[rel_df["project"] == project])
    return sorted(pd.to_datetime(pdf["release_date"]).tolist())


def target_cycles(rel_df: pd.DataFrame, project: str, version: str):
    """対象リリース R と直前リリースの開発サイクル境界を返す。

    返り値: (cs_R, ce_R, cs_prev)
      - cs_R  = 直前リリース日（R のサイクル開始）
      - ce_R  = R のリリース日（R のサイクル終了）
      - cs_prev = さらに 1 つ前のリリース日（直前リリースのサイクル開始）／無ければ None
    """
    dates = _cleaned_release_dates(rel_df, project)
    target = rel_df[(rel_df["project"] == project) & (rel_df["version"] == version)]
    if target.empty:
        raise ValueError(f"リリースが見つかりません: {project} {version}")
    ce_R = pd.to_datetime(target["release_date"].iloc[0])
    earlier = [d for d in dates if d < ce_R]
    if not earlier:
        raise ValueError(f"直前リリースが見つかりません: {project} {version}")
    cs_R = earlier[-1]
    before_cs_R = [d for d in earlier if d < cs_R]
    cs_prev = before_cs_R[-1] if before_cs_R else None
    return cs_R.to_pydatetime(), ce_R.to_pydatetime(), (cs_prev.to_pydatetime() if cs_prev is not None else None)


def _day_of(dt: datetime, day_aligned: bool):
    """リリース日時を日付にする。day_aligned なら最も近い 0 時に丸め、そうでなければ切り捨てる。"""
    return (_midnight(dt) if day_aligned else dt).date()


def cycle_days(cs_R: datetime, ce_R: datetime, day_aligned: bool) -> int:
    """対象サイクルの長さ L_v（日）＝ ce − cs（design.md §17.3）。"""
    return (_day_of(ce_R, day_aligned) - _day_of(cs_R, day_aligned)).days


def evaluation_days(cs_R: datetime, ce_R: datetime, day_aligned: bool = True) -> list:
    """評価日 [cs, ce − 1] の全部の日付（古い順。L_v 個。design.md §17.3）。i 番目の日の横軸の位置は u ＝ i ÷ L_v。"""
    cs = _day_of(cs_R, day_aligned)
    return [cs + timedelta(days=i) for i in range(cycle_days(cs_R, ce_R, day_aligned))]


def record_start_daily(cs_R: datetime, window_days: int, depth_days: int, margin_days: int = 0,
                       day_aligned: bool = True) -> datetime:
    """レコード生成の開始日（design.md §17.4）：最も古い学習の日 cs − 1 − (D_v − 1) − W ＋ 1 から、余裕を引く。"""
    start = _day_of(cs_R, day_aligned) - timedelta(days=depth_days + window_days - 1 + margin_days)
    return datetime(start.year, start.month, start.day)


def previous_releases(rel_df: pd.DataFrame, project: str, ce_R: datetime, oldest, day_aligned: bool = True) -> list:
    """R より前のリリースの日付（新しい順。先頭は 1 つ前 ＝ cs）。日付 oldest より前のものは除く（図の線。design.md §17.6）。"""
    days = [_day_of(d.to_pydatetime(), day_aligned) for d in _cleaned_release_dates(rel_df, project)
            if d < pd.Timestamp(ce_R)]
    return sorted({d for d in days if d >= oldest}, reverse=True)


def position_of_days(ce_R: datetime, step_days: int, grid: int, day_aligned: bool) -> dict:
    """リリースの日 ce から刻みずつさかのぼり、{日付 -> 位置 p（0..grid-1）} を返す（design.md §4.3）。

    評価日は [ce − 刻み×grid, ce − 1] の 刻み×grid 日。位置は p = ⌊(ce − 1 − x) ÷ 刻み⌋ で、
    p = 0 がリリースの直前の刻み日数分。どの列も刻みと同じ日数になる（いちばん遠い列は
    直前のリリースの日より前の日を含むことがある）。
    位置は「評価日をまとめる表示単位」であり、学習には関与しない。
    キーは date（day_sets のキーと合わせる）。
    """
    ce = _day_of(ce_R, day_aligned)
    out: dict = {}
    for back in range(1, step_days * grid + 1):      # back = ce − x（1 〜 刻み×grid 日）
        out[ce - timedelta(days=back)] = (back - 1) // step_days
    return out


def fraction_step(cycle_len_days: int, parts: int) -> int:
    """重みあり版の 3 × 3（design.md §15。pretrained_encoders/design.md §15.9。2026-10-22）の刻み ＝ 周期 ÷ parts を四捨五入した日数（1 以上）。"""
    return max(1, int(round(cycle_len_days / parts)))


def position_by_fraction(ce_R: datetime, cycle_len_days: int, parts: int, day_aligned: bool) -> dict:
    """周期を parts 等分して {日付 -> 位置 p（0..parts−1）} を返す（2026-10-22。重みあり版の 3 × 3）。

    評価日は [ce − 周期, ce − 1] の周期ぶんの日。p ＝ ⌊(ce − 1 − x の日数) ÷ 周期 × parts⌋ で、p ＝ 0 がリリース直前の 1/parts。
    割り切れないときは列によって 1 日ほど長さが違う。
    """
    ce = _day_of(ce_R, day_aligned)
    n = max(1, int(cycle_len_days))
    return {ce - timedelta(days=back): min(parts - 1, (back - 1) * parts // n) for back in range(1, n + 1)}


def record_start_fraction(ce_R: datetime, cycle_len_days: int, window_days: int, step_days: int, parts: int,
                          margin_days: int = 0, day_aligned: bool = True) -> datetime:
    """3 × 3 のレコード生成の開始日（2026-10-22）：最初の評価日（ce − 周期）− 窓長 − 刻み ×（parts − 1）− 余裕。"""
    ce = _day_of(ce_R, day_aligned)
    start = ce - timedelta(days=cycle_len_days + window_days + step_days * (parts - 1) + margin_days)
    return datetime(start.year, start.month, start.day)


def record_start(ce_R: datetime, window_days: int, step_days: int, grid: int,
                 margin_days: int = 0, day_aligned: bool = True) -> datetime:
    """レコード生成の開始日を逆算する（design.md §4.4）。

    最古の学習データが要るのは「いちばん遠い列の最初の評価日 × 最大距離 d = grid−1」の組み合わせ：
        最初の評価日   = ce − 刻み×grid（直前のリリースの日以前のこともある。§4.3）
        学習期間の開始 = 最初の評価日 − 窓長 − 刻み×(grid−1)
    （例：窓長・刻み 7 日、grid 26 なら ce から 182 + 182 日）。余裕を足して返す。
    旧方式の「直前リリース日から」では足りない（nova 26.0.0 で 7 日不足）ため、式で逆算する。
    """
    ce = _day_of(ce_R, day_aligned)
    back = step_days * grid + window_days + step_days * (grid - 1) + margin_days
    start = ce - timedelta(days=back)
    return datetime(start.year, start.month, start.day)
