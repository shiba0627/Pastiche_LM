"""共通正規化のテスト。本物の作品ではなく、短い合成文だけを使う。"""

from pastiche_lm.preprocess.normalize import (
    blank_run_lengths,
    blank_space_only_lines,
    collapse_blank_lines,
    fix_leading_halfwidth,
    is_separator,
    normalize_newlines,
    normalize_separators,
    normalize_text,
    strip_trailing_ws,
)

SEP = "－＝■"


def test_newlines_and_zero_width():
    text, n = normalize_newlines("﻿　朝だ。\r\n　夜​だ。\r")
    assert text == "　朝だ。\n　夜だ。\n"
    assert n == 4  # CR 2 個 + BOM + ゼロ幅空白


def test_trailing_ws_removed_from_separator():
    text, n = strip_trailing_ws("－－－　\n－－－ \n　猫が鳴いた。　")
    assert text == "－－－\n－－－\n　猫が鳴いた。"
    assert n == 3


def test_space_only_lines_become_blank():
    text, n = blank_space_only_lines("　雨だ。\n　\n \n　　\n　晴れた。")
    assert text == "　雨だ。\n\n\n\n　晴れた。"
    assert n == 3


def test_leading_halfwidth_becomes_one_fullwidth_space():
    text, n = fix_leading_halfwidth("  犬が走る。\n 　鳥が飛ぶ。\n　魚が泳ぐ。")
    assert text == "　犬が走る。\n　鳥が飛ぶ。\n　魚が泳ぐ。"
    assert n == 2


def test_dialogue_only_lines_are_not_separators():
    for line in ["「……」", "「……！？」", "　……。", "『…………』", "（……！）"]:
        assert not is_separator(line, SEP)
    for line in ["－－－", "＝＝＝＝＝＝＝＝＝＝", "■", "■　■　■", "　■■■■"]:
        assert is_separator(line, SEP)


def test_separators_keep_symbol_and_length():
    text, n, shapes = normalize_separators("　■■■■\n＝＝＝＝＝\n－－－\n「……」", SEP)
    assert text == "■■■■\n＝＝＝＝＝\n－－－\n「……」"
    assert n == 1  # 字下げのあった ■ の行だけが変わる
    assert shapes == {"■×4": 1, "＝×5": 1, "－×3": 1}


def test_collapse_blank_lines_and_trim():
    text, n = collapse_blank_lines("\n\n　一。\n\n\n　二。\n\n　三。\n\n")
    assert text == "　一。\n\n　二。\n\n　三。"
    assert n == 1  # 3行以上の改行（空行2行以上）は本文の途中の1箇所。先頭と末尾は strip で除く


def test_blank_run_lengths():
    assert blank_run_lengths("a\n\nb\n\n\nc") == {1: 1, 2: 1}


def test_full_pipeline_keeps_fullwidth_and_double_indent():
    src = "　第１２章のＡＢＣ。\n　　↓下がった行\n\n　\n\n「……」\n－－－　\n"
    text, counts, shapes = normalize_text(src, SEP)
    assert text == "　第１２章のＡＢＣ。\n　　↓下がった行\n\n「……」\n－－－"
    assert "１２" in text and "ＡＢＣ" in text  # 全角英数字は変えない
    assert counts["空白だけの行を空行にした数"] == 1
    assert shapes == {"－×3": 1}
