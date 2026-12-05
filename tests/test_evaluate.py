"""生成と評価の前処理・集計のテスト（GPU とモデルは使わない）。合成文と1文字 = 1トークンの偽のトークナイザを使う。"""

import math

from pastiche_lm.evaluate import MemorizationIndex, cut_scenes, markdown_table, scene_example, weighted_nll
from pastiche_lm.generate import prepare_prompt, to_fullwidth_alnum

BOS = 1


class CharTokenizer:
    bos_token_id, eos_token_id, pad_token_id = BOS, 2, 4

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [100 + ord(c) % 1000 for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out


TOK = CharTokenizer()


def lines(n: int, width: int = 9) -> str:
    """字下げ + width 文字の行を n 行（各行は改行を含めて width + 2 文字）。"""
    return "".join("　" + chr(0x3042 + i % 40) * width + "\n" for i in range(n))


# --- 入力の準備 ---------------------------------------------------------------


def test_fullwidth_only_alnum():
    assert to_fullwidth_alnum("Ab9 x-1。") == "Ａｂ９ ｘ-１。"


def test_prepare_prompt_normalizes_and_adds_bos():
    ids, used, cut = prepare_prompt("\n\n　朝だ。　\n　\nRoom 3", TOK, 100, True)
    assert used == "　朝だ。\n\nＲｏｏｍ ３"  # 先頭の空行を除き、行末の空白を消し、半角英数字を全角に
    assert ids[0] == BOS and len(ids) == len(used) + 1 and not cut


def test_prepare_prompt_keeps_ending_newline_or_not():
    assert prepare_prompt("　文の途中", TOK, 100, False)[1] == "　文の途中"
    assert prepare_prompt("　文。\n\n", TOK, 100, False)[1] == "　文。\n"


def test_prepare_prompt_truncates_at_line_start():
    text = lines(20)  # 220 文字
    ids, used, cut = prepare_prompt(text, TOK, 100, False)
    assert cut and len(ids) <= 100
    assert used.startswith("　") and text.endswith(used)  # 行の頭から始まる末尾部分


# --- 場面の切り出し --------------------------------------------------------------


def test_cut_scenes_boundaries_and_limits():
    text = "題\n\n" + lines(100)  # 3 + 1100 文字
    scenes = cut_scenes(text, TOK, [0.4, 0.7], prompt_tokens=200, answer_tokens=100)
    assert len(scenes) == 2
    for s in scenes:
        assert s["prompt_tokens"] <= 200 and s["answer_tokens"] <= 100
        assert s["prompt"].startswith("　") and s["answer"].startswith("　")  # 行の頭で区切る
        assert s["answer"].endswith("\n")
        assert s["prompt"] + s["answer"] in text
    assert scenes == cut_scenes(text, TOK, [0.4, 0.7], 200, 100)  # 毎回同じ


def test_scene_answer_only_labels():
    ex = scene_example("ab", "cde", TOK)
    assert ex["input_ids"][0] == BOS and len(ex["input_ids"]) == 6
    assert ex["labels"][:3] == [-100, -100, -100] and ex["labels"][3:] == ex["input_ids"][3:]


# --- 集計 ----------------------------------------------------------------------


def test_weighted_nll_weights_by_tokens():
    r = weighted_nll([(2.0, 100), (4.0, 300)])
    assert r["loss"] == 3.5 and r["tokens"] == 400 and r["perplexity"] == round(math.exp(3.5), 2)


def test_markdown_table():
    assert markdown_table(["a", "b"], [[1, 2]]) == "| a | b |\n|---|---|\n| 1 | 2 |\n"


# --- 丸暗記の検査 ---------------------------------------------------------------


SOURCE = "".join(chr(0x4E00 + (i * 7919) % 2000) for i in range(500))  # 繰り返しのない合成文


def test_memorization_finds_exact_copy_and_length():
    idx = MemorizationIndex([SOURCE], 50)
    gen = "ああああ" + SOURCE[100:180] + "いいいい"  # 80 文字の一致
    r = idx.check(gen)
    assert r["matches"] == 1 and r["longest"] == 80
    assert r["covered_ratio"] == round(80 / len(gen), 4)


def test_memorization_ignores_short_overlap():
    idx = MemorizationIndex([SOURCE], 50)
    r = idx.check("ああ" + SOURCE[10:59] + "いい")  # 49 文字は数えない
    assert r["matches"] == 0 and r["longest"] == 0


def test_memorization_confirms_hash_hits():
    idx = MemorizationIndex([SOURCE], 50)
    fake = "う" * 50
    # 別の文字列が同じハッシュ値に当たった場合を作る：索引を書き換えて、偽の位置を指させる。
    idx.index[hash(fake)] = (0, 0)
    assert idx.check(fake)["matches"] == 0
