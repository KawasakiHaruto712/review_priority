"""モデルに入れる特徴量の一覧（design.md §12.5・§16.1。2026-10-18 追加、2026-12-16 にリポジトリごとに改めた）。

選び直し（feature_table/design.md §3.5）で残った特徴量の名前を、リポジトリごとにここへコードとして直接書く
（selection の CSV を実行時に読まない：CSV が変わったときに、知らないうちに特徴量が変わるのを防ぐため）。
名前は feature_table の表の 79 個（ALL_FEATURE_NAMES）にあるものだけで、並びは表の並び。
モデルの入力の並び（エンコーダの入力の数・Scaler・config.json・寄与度分析）はすべて model_features(project) を使う。
このファイルは表の値に効かないので、表の指紋の材料に入れない（feature_table/design.md §2.5）。

2026-12-16：6 件共通の MODEL_FEATURES（2026-10-18 の割合 2/3 の決まりで残した 55 個）は消した（本人判断。design.md §16.1）。
直し忘れた場所が古い 55 個のまま黙って動かず、読み込みで止まるようにするため。
"""

# リポジトリ → 残った特徴量（表の並び）。選び直しの結果を確かめてから書く（design.md §16.1・§16.7 の 2）。
MODEL_FEATURES_BY_PROJECT: dict[str, list[str]] = {
}


class NoFeatureListError(KeyError):
    """そのリポジトリの特徴量の一覧がまだない（design.md §16.1）。"""


def model_features(project: str) -> list[str]:
    """そのリポジトリのモデルに入れる特徴量の並び（コピーを返す）。一覧がなければ止める。"""
    if project not in MODEL_FEATURES_BY_PROJECT:
        raise NoFeatureListError(
            f"[{project}] 12/16 の選び直しの特徴量の一覧がありません（features/feature_set.py の MODEL_FEATURES_BY_PROJECT。"
            f"選び直しの結果を確かめてから書く。design.md §16.1）")
    return list(MODEL_FEATURES_BY_PROJECT[project])
