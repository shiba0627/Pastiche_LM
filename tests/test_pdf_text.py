"""PDF 抽出の規則のテスト。PDF は使わず、合成した文字の座標だけで確かめる。"""

import pytest

from pastiche_lm.config import load_config
from pastiche_lm.extract.pdf_text import (
    Char,
    Column,
    Geometry,
    assemble,
    attach_ruby,
    classify,
    group_columns,
    text_stats,
)

SIZE = 14.0
TOP = 100.0
PER_COLUMN = 30  # 満杯の列の文字数
BOTTOM = TOP + (PER_COLUMN - 1) * SIZE
PITCH = 22.7
GEOM = Geometry(size=SIZE, top=TOP, bottom=BOTTOM, pitch=PITCH)


@pytest.fixture(scope="module")
def cfg():
    return load_config("data")["extract"]


def col(text: str, x: float, page: int = 0, start: float = TOP) -> Column:
    """上から text を1文字ずつ並べた列を作る。"""
    chars = [Char(x, start + i * SIZE, c, SIZE) for i, c in enumerate(text)]
    return Column(page=page, x=x, chars=chars)


def full(text: str = "あ") -> str:
    """満杯の列になる文字列（PER_COLUMN 文字）。"""
    return (text * PER_COLUMN)[:PER_COLUMN]


def x_at(i: int) -> float:
    """右から i 番目の列の x 座標（縦書きは右から左）。"""
    return 700 - i * PITCH


def test_group_columns_reads_right_to_left_and_top_to_bottom():
    chars = [
        Char(x_at(1), TOP + SIZE, "え", SIZE),
        Char(x_at(0), TOP + SIZE, "い", SIZE),
        Char(x_at(1), TOP, "う", SIZE),
        Char(x_at(0), TOP, "あ", SIZE),
    ]
    cols = group_columns(chars, page=0, tol=SIZE * 0.5)
    assert ["".join(c.c for c in cl.chars) for cl in cols] == ["あい", "うえ"]


def test_full_column_followed_by_plain_text_is_joined(cfg):
    kind, brk, blank = classify(col(full(), x_at(0)), col("いう", x_at(1)), GEOM, cfg)
    assert (brk, blank) == (False, False)


def test_short_column_ends_paragraph(cfg):
    _, brk, blank = classify(col("あい", x_at(0)), col("う", x_at(1)), GEOM, cfg)
    assert (brk, blank) == (True, False)


def test_hanging_punctuation_below_bottom_counts_as_full(cfg):
    # 下端より1文字下まで伸びた列（句読点のぶら下げ）は満杯として扱い、次の列とつなぐ。
    _, brk, _ = classify(col(full() + "。", x_at(0)), col("い", x_at(1)), GEOM, cfg)
    assert brk is False


@pytest.mark.parametrize("first", ["　", "「"])
def test_full_column_then_space_or_bracket_starts_new_paragraph(cfg, first):
    _, brk, _ = classify(col(full(), x_at(0)), col(first + "い", x_at(1)), GEOM, cfg)
    assert brk is True


def test_blank_columns_become_exactly_one_blank_line(cfg):
    # 空の列が3つ（間隔4倍）あっても、空行は1行だけ。
    cols = [col("あ", x_at(0)), col("い", x_at(4)), col("う", x_at(5))]
    text, kinds, _, _ = assemble(cols, GEOM, cfg, with_ruby=False)
    assert text == "あ\n\nい\nう\n"
    assert kinds["空の列あり"] == 1


def test_page_boundary_and_empty_pages_make_no_blank_line(cfg):
    # 1ページ目の最後の列 → (文字のない2ページ目は列がない) → 3ページ目の最初の列。
    # x が大きく戻るが、ページが違うので空行にしない。満杯なのでつなぐ。
    cols = [col(full("あ"), x_at(20), page=0), col("い", x_at(0), page=2)]
    text, _, _, _ = assemble(cols, GEOM, cfg, with_ruby=False)
    assert "\n\n" not in text
    assert text == full("あ") + "い\n"


def test_positionally_indented_column_gets_fullwidth_space(cfg):
    # 空白の文字がなく、1文字分下がった位置から始まる列には、全角空白を1つ補う。
    cols = [col("あい", x_at(0)), col("うえ", x_at(1), start=TOP + SIZE)]
    text, kinds, _, added = assemble(cols, GEOM, cfg, with_ruby=False)
    assert text == "あい\n　うえ\n"
    assert added == {1: 1}
    assert kinds["途中で終わる→位置が下がった列"] == 1


def test_lowered_column_that_also_starts_with_space_keeps_both(cfg):
    # 位置が1文字下がり、さらに全角空白で始まる列は、見た目どおり2文字分の字下げになる。
    cols = [col("あ", x_at(0)), col("　い", x_at(1), start=TOP + SIZE)]
    text, _, _, _ = assemble(cols, GEOM, cfg, with_ruby=False)
    assert text == "あ\n　　い\n"


def _ruby_page():
    # 親の列「あ漢字い」と、その右隣の列「おか」。ルビ「かんじ」は PDF と同じく
    # 親の列から列間隔の半分だけ右に置く。そこは右隣の列とのちょうど中間になる。
    base = col("あ漢字い", x_at(1))
    right_neighbor = col("おか", x_at(0))
    ruby_x = base.x + PITCH / 2
    mid = (base.chars[1].y + base.chars[2].y) / 2
    ruby = [Char(ruby_x, mid - 7, "か", 7.0), Char(ruby_x, mid, "ん", 7.0), Char(ruby_x, mid + 7, "じ", 7.0)]
    return [right_neighbor, base], ruby


def test_ruby_attaches_to_left_column_even_when_equidistant():
    cols, ruby = _ruby_page()
    assert attach_ruby(cols, ruby, SIZE, margin=0.4) == 0
    assert cols[0].ruby == []  # 右隣の列には付かない
    assert cols[1].ruby == [(1, 3, "かんじ")]


def test_ruby_drop_and_annotate():
    cols, ruby = _ruby_page()
    attach_ruby(cols, ruby, SIZE, margin=0.4)
    assert cols[1].text(with_ruby=False) == "あ漢字い"
    assert cols[1].text(with_ruby=True) == "あ｜漢字《かんじ》い"


def test_text_stats_counts_one_char_lines():
    s = text_stats("あいう\nえ\n\nおか\n")
    assert s["空でない行"] == 3
    assert s["空行"] == 1
    assert s["1文字だけの行"] == 1
    assert s["文字数（改行を除く）"] == 6
