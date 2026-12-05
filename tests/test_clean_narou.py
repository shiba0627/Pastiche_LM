"""なろう版の整形と話の分割のテスト。本物の作品ではなく、なろう版 PDF の形だけを真似た合成文を使う。"""

import pytest

from pastiche_lm.config import load_config
from pastiche_lm.preprocess.clean_narou import process

# 合成した文書。前付け → 1章の見出し → 3話（前書き・後書き付きの話、「話　「」の形の見出し、
# 番号のない話）→ 章の終わりの印と次の章の見出し → 4話目。
DOC = "\n".join([
    "注意事項",
    "",
    "　この文書はテスト用の架空の作品です。",
    "【作品名】",
    "　架空の物語",
    "ＨＴＴＰ：／／ＥＸＡＭＰＬＥ／",
    "　プロローグ",
    "",
    "　朝、少女は目を覚ました。",
    "",
    "「……」",
    "　第一話「はじまり」（前書き）",
    "",
    "　読んでくださりありがとうございます。",
    "　第一話「はじまり」",
    "",
    "　窓の外で鳥が鳴いた。　",
    "　",
    "",
    "－－－　",
    "",
    "　　↓階段の行",
    "　第一話「はじまり」（後書き）",
    "",
    "　次回もよろしくお願いします。",
    "　　第二話　「ふたつめ」",
    "",
    "　昼になった。",
    "　　　寄り道の話（前書き）",
    "",
    "　番外の前書きです。",
    "　　　寄り道の話",
    "",
    "　少年は道をそれた。",
    "",
    "第１章　テスト編　－ 終 －",
    "",
    "新章",
    "第２章　つづき編",
    "　第三話「さいご」",
    "",
    "　夜が来た。",
    "",
])


@pytest.fixture(scope="module")
def cfg():
    return load_config("data")["preprocess"]


@pytest.fixture(scope="module")
def result(cfg):
    return process(DOC, cfg)


def titles(result):
    return [m["title"] for m in result["meta"]]


def test_front_matter_dropped(result):
    assert result["stats"]["前付け（除去）"]["行数"] == 6
    assert all("注意事項" not in t and "作品名" not in t for t in result["texts"])


def test_episodes_and_heading_variants(result):
    assert titles(result) == ["プロローグ", "第一話「はじまり」", "第二話　「ふたつめ」", "寄り道の話", "第三話「さいご」"]
    assert result["stats"]["見出し"] == {"本文": 5, "前書き": 2, "後書き": 1}
    assert result["unpaired"] == []


def test_title_blank_body_format(result):
    first = result["texts"][0]
    assert first == "プロローグ\n\n　朝、少女は目を覚ました。\n\n「……」\n"


def test_notes_excluded_by_default(result):
    joined = "".join(result["texts"])
    assert "ありがとうございます" not in joined
    assert "次回も" not in joined
    assert "番外の前書き" not in joined
    ep1 = result["meta"][1]
    assert ep1["preface"] == "0002-preface" and ep1["afterword"] == "0002-afterword"
    assert ep1["notes_included"] == []
    assert result["stats"]["前書き・後書き"]["外した数"] == 3


def test_normalization_inside_episode(result):
    assert result["texts"][1] == "第一話「はじまり」\n\n　窓の外で鳥が鳴いた。\n\n－－－\n\n　　↓階段の行\n"


def test_chapter_lines_removed_and_recorded(result):
    joined = "".join(result["texts"])
    assert "終" not in joined and "新章" not in joined and "つづき編" not in joined
    assert result["meta"][3]["chapter"] is None
    assert result["meta"][4]["chapter"] == "新章　第２章　つづき編"
    assert result["stats"]["正規化で変えた箇所"]["除いた章の見出し行"] == 2
    assert result["stats"]["正規化で変えた箇所"]["除いた章の終わりの印"] == 1


def test_blank_run_histograms(result):
    s = result["stats"]
    # 「　」だけの行が空行の隣にあるため、まとめる前は2行続く箇所が1つある。
    assert s["空行の連続の分布（空白だけの行を空行にした後、まとめる前）"].get(2) == 1
    assert max(s["空行の連続の分布（整形後）"]) == 1


def test_notes_can_be_kept(cfg):
    kept = process(DOC, {**cfg, "author_notes": "keep"})
    assert "ありがとうございます" in kept["texts"][1] and "次回も" in kept["texts"][1]
    one = process(DOC, cfg, keep_notes={"0002-afterword"})
    assert "次回も" in one["texts"][1] and "ありがとうございます" not in one["texts"][1]
    assert one["meta"][1]["notes_included"] == ["0002-afterword"]
