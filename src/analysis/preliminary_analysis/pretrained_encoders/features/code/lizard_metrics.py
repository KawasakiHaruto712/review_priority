"""Lizard でファイルの複雑度・ネストの深さ・メソッドを数える（design.md §13.9.2・決まり⑥）。

- 読めるファイル：`lizard_languages.get_reader_for(ファイル名)` が言語を返すものだけ（返さないものを Lizard は C++ として読むため）。
- ファイルの複雑度＝`FileInformation.CCN`（全関数の CCN の合計）、ネストの深さ＝`FileInformation.ND`（全関数の最大のネストの深さの合計）。
- 中身の読み方は Lizard の `auto_read` と同じ：先頭が BOM なら utf-8-sig、そうでなければ UTF-8 の文字として読み（改行は \\n にそろう）、
  読めなければ UTF-8 で読めないバイトを捨てて読む。Lizard は既定の文字コード（この Mac では UTF-8）で読むが、
  機械によって変わらないように UTF-8 に固定する。
- 解析は `FileAnalyzer.analyze_source_code` と同じ手順。RecursionError で止まったら、道具どおり途中までの値を使い、止まったことを返す（⑥）。
- 中身が `C.ISOLATE_BYTES` を超えるファイルは、`MetricsCache` が使い捨ての別プロセス（`lizard_isolated`）で同じ `analyze` を呼ぶ
  （design §13.9.7 m。大きいファイルを読むメモリが OS に返されず積み上がるのを防ぐ）。
"""
from __future__ import annotations

import codecs
from collections import OrderedDict
from dataclasses import dataclass

import lizard
from lizard_core.extensions import get_extensions
from lizard_core.file_info_builder import FileInfoBuilder
from lizard_languages import get_reader_for

from src.analysis.preliminary_analysis.pretrained_encoders.features.code import constants as C

MethodKey = tuple[str, tuple[str, ...]]      # 名前＋引数（PyDriller の Method.__eq__ と同じ材料）


@dataclass(frozen=True)
class FileMetrics:
    ccn: int                                     # ファイルの複雑度
    nd: int                                      # ファイルのネストの深さ
    methods: dict[MethodKey, list[tuple[int, int]]]   # メソッドごとの (始まりの行, 終わりの行)。同じ名前＋引数が複数あれば全部
    recursion: bool                              # RecursionError で途中まで

    @property
    def has_duplicate_methods(self) -> bool:
        return any(len(v) > 1 for v in self.methods.values())


def check_version() -> None:
    v = getattr(lizard, "version", None)
    if v != C.LIZARD_VERSION:
        raise RuntimeError(f"Lizard の版が {v} です（設計は {C.LIZARD_VERSION}。値が変わりうるので止めます）")


def reader_for(path: str):
    """読めるファイルなら Lizard の読み手のクラス、読めなければ None。"""
    return get_reader_for(path)


def decode_like_lizard(data: bytes) -> str:
    """Lizard の auto_read と同じ読み方（文字コードは UTF-8 に固定）。"""
    if data[:32].startswith(codecs.BOM_UTF8):
        return _universal_newlines(data.decode("utf-8-sig"))
    try:
        return _universal_newlines(data.decode("utf-8"))
    except UnicodeDecodeError:
        return data.decode("utf8", "ignore")      # auto_read の読めないとき（改行はそのまま）


def _universal_newlines(text: str) -> str:
    """io.open のテキストの読み方（newline=None）と同じく、\\r\\n と \\r を \\n にそろえる。"""
    if "\r" not in text:
        return text
    return text.replace("\r\n", "\n").replace("\r", "\n")


def analyze(path: str, data: bytes) -> FileMetrics | None:
    """読めないファイルなら None。"""
    reader_cls = reader_for(path)
    if reader_cls is None:
        return None
    # 拡張（ND）は FunctionInfo を読み込みの時に書き換えるので、FileInfoBuilder（最初の関数を作る）より前に読む（Lizard の CLI と同じ順）
    processors = get_extensions(C.LIZARD_EXTENSIONS)
    context = FileInfoBuilder(path)
    reader = reader_cls(context)
    tokens = reader.generate_tokens(decode_like_lizard(data))
    recursion = False
    try:                                          # lizard_core/file_analyzer.py の analyze_source_code と同じ
        for processor in processors:
            tokens = processor(tokens, reader)
        for _ in reader(tokens, reader):
            pass
    except RecursionError:
        recursion = True
    info = context.fileinfo
    methods: dict[MethodKey, list[tuple[int, int]]] = {}
    for fn in info.function_list:
        methods.setdefault((fn.name, tuple(fn.parameters)), []).append((fn.start_line, fn.end_line))
    return FileMetrics(ccn=int(info.CCN), nd=int(info.ND), methods=methods, recursion=recursion)


class MetricsCache:
    """中身の SHA とファイル名ごとに Lizard の結果を覚える（同じファイルの同じ中身は版をまたいで何度も出るため）。

    ファイル名も鍵に入れる（読み手は名前で決まるので、同じ中身でも名前が違えば結果が違いうる）。
    中身が isolate_bytes を超えるファイルは、使い捨ての別プロセスで読む（design §13.9.7 m。値は同じ）。
    """

    def __init__(self, size: int = C.CACHE_FILES, isolate_bytes: int = C.ISOLATE_BYTES):
        self.size = size
        self.isolate_bytes = isolate_bytes
        self._d: OrderedDict[tuple[str, str], FileMetrics] = OrderedDict()
        self.hits = self.misses = 0
        self.isolated = 0                         # 別プロセスで読んだファイルの数

    def get(self, sha: str, path: str, read_blob) -> FileMetrics | None:
        if reader_for(path) is None:
            return None
        key = (sha, path)
        got = self._d.get(key)
        if got is not None:
            self._d.move_to_end(key)
            self.hits += 1
            return got
        self.misses += 1
        data = read_blob(sha)
        if len(data) > self.isolate_bytes:
            from src.analysis.preliminary_analysis.pretrained_encoders.features.code.lizard_isolated import analyze_isolated
            self.isolated += 1
            got = analyze_isolated(path, data)
        else:
            got = analyze(path, data)
        del data
        self._d[key] = got
        if len(self._d) > self.size:
            self._d.popitem(last=False)
        return got
