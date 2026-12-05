"""共通の正規化（SPEC 5.3）。作品の形式に依存しない、文字と空白の整え方だけを置く。

方針：
- Unicode NFKC 正規化は使わない。全角の記号・英数字や三点リーダ（…）を半角や別の文字に
  変えてしまい、小説の文体の情報が失われるため。全角英数字もそのまま残す
  （このデータは英数字がすべて全角で、縦書きの表記として真似したい文体の一部なので）。
- 段落の初めの字下げ（全角空白）は残す。2個以上の字下げも、作者が意図して文字の位置を
  下げたもの（階段状の行など）なので、そのまま残す。

各関数は (変換後のテキスト, 変えた箇所の数) を返す。数は統計としてログに残す。
"""

from __future__ import annotations

import re
from collections import Counter

FULLWIDTH_SPACE = "　"
SPACES = " 　"
# 見えないのに文字として数えられ、トークン化にも影響する文字。PDF 抽出で混じることがある。
ZERO_WIDTH = "﻿​‌‍⁠"


def normalize_newlines(text: str) -> tuple[str, int]:
    """改行を LF に揃え、BOM とゼロ幅文字を消す。"""
    n = text.count("\r") + sum(text.count(c) for c in ZERO_WIDTH)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for c in ZERO_WIDTH:
        text = text.replace(c, "")
    return text, n


def _map_lines(text: str, fn) -> tuple[str, int]:
    lines = text.split("\n")
    out = [fn(ln) for ln in lines]
    return "\n".join(out), sum(a != b for a, b in zip(lines, out))


def strip_trailing_ws(text: str) -> tuple[str, int]:
    """行末の空白（全角・半角）を消す。縦書きでは行末の空白は見えず、意味を持たないため。

    区切り線の「－－－　」も、これで「－－－」と同じ形になる。
    """
    return _map_lines(text, lambda ln: ln.rstrip(SPACES))


def blank_space_only_lines(text: str) -> tuple[str, int]:
    """空白だけの行を空行にする。PDF では字下げの空白だけが入った列で、見た目は空行と同じ。"""
    return _map_lines(text, lambda ln: "" if ln and not ln.strip(SPACES) else ln)


_LEADING = re.compile(r"^[ 　]+")


def fix_leading_halfwidth(text: str) -> tuple[str, int]:
    """行頭の空白に半角空白が混じっていたら、全角空白1個にする。

    本文の字下げはすべて全角空白で、半角の混じった行頭は抽出のずれ（数行だけ）なので、
    ほかの段落の書き出しと形を揃える。全角空白だけの字下げは変えない。
    """

    def fix(ln: str) -> str:
        m = _LEADING.match(ln)
        if not m or " " not in m.group() or not ln[m.end():]:
            return ln
        return FULLWIDTH_SPACE + ln[m.end():]

    return _map_lines(text, fix)


def separator_regex(chars: str) -> re.Pattern:
    """指定した記号と空白だけでできた行（区切り線）に合う正規表現。記号が1つ以上必要。"""
    c = re.escape(chars)
    return re.compile(rf"^[ 　]*[{c}][{c} 　]*$")


def is_separator(line: str, chars: str) -> bool:
    return bool(separator_regex(chars).match(line))


def normalize_separators(text: str, chars: str) -> tuple[str, int, Counter]:
    """区切り線の前後の空白を除く。記号の種類と長さは作者が書いたまま残す。

    「－－－」は場面の切れ目、長い「＝」や「－」の行は作中の文書や挿入を囲む枠、のように
    形ごとに役割が違うので、1つの形にまとめない。区切り線の前後の空行も増減させない。
    「……」だけの台詞の行（括弧付き）や「　……。」は、記号以外を含むので対象外。

    返り値の3つ目は、区切り線の形（空白を除いたもの）ごとの数。
    """
    pat = separator_regex(chars)
    shapes: Counter = Counter()

    def fix(ln: str) -> str:
        if pat.match(ln):
            s = ln.strip(SPACES)
            shapes[s[0] + "×" + str(len(s))] += 1
            return s
        return ln

    out, n = _map_lines(text, fix)
    return out, n, shapes


def blank_run_lengths(text: str) -> Counter:
    """空行（空の行）が何行続いているかの分布。まとめる前後で比べるために数える。"""
    runs: Counter = Counter()
    n = 0
    for ln in text.split("\n"):
        if ln == "":
            n += 1
        else:
            if n:
                runs[n] += 1
            n = 0
    if n:
        runs[n] += 1
    return runs


def collapse_blank_lines(text: str) -> tuple[str, int]:
    """続いた空行を1行にまとめ、先頭と末尾の空行を除く（SPEC 5.3：連続する空行は最大1行）。

    抽出の段階で空行はすでに1行にまとめてあり、2行以上続くのは、空白だけの行が空行の隣に
    あった箇所だけ（作者が空行を重ねた箇所ではない）。
    """
    n = len(re.findall(r"\n{3,}", text))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip("\n"), n


def normalize_lines(text: str) -> tuple[str, Counter]:
    """行単位の正規化（見出しの検出より前に行う）：改行、行末の空白、空白だけの行、行頭の半角空白。"""
    counts: Counter = Counter()
    text, counts["改行・ゼロ幅文字"] = normalize_newlines(text)
    # 空白だけの行を先に空行にする。行末の空白の削除を先にすると、空白だけの行もそこで空になり、
    # 何行あったかを数えられないため（結果のテキストはどちらの順でも同じ）。
    text, counts["空白だけの行を空行にした数"] = blank_space_only_lines(text)
    text, counts["行末の空白を消した行"] = strip_trailing_ws(text)
    text, counts["行頭の半角空白を全角にした行"] = fix_leading_halfwidth(text)
    return text, counts


def normalize_text(text: str, separator_chars: str) -> tuple[str, Counter, Counter]:
    """正規化の全手順。返り値は (テキスト, 変えた箇所の数, 区切り線の形ごとの数)。"""
    text, counts = normalize_lines(text)
    text, counts["区切り線の空白を除いた行"], shapes = normalize_separators(text, separator_chars)
    text, counts["空行の連続をまとめた箇所"] = collapse_blank_lines(text)
    return text, counts, shapes
