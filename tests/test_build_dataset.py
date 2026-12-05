"""学習データ構築のテスト。本物のトークナイザと作品は使わず、1文字 = 1トークンの偽のトークナイザと
合成文で確かめる。"""

import pytest

from pastiche_lm.build_dataset import build, chunk_episode, roundtrip_diff, select_val


class CharTokenizer:
    """1文字を1トークンとする偽のトークナイザ。decode で文字を置き換えたり消したりできる。"""

    def __init__(self, replace: dict[str, str] | None = None):
        self.replace = replace or {}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": [ord(c) for c in text]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(i, i + 1) for i in range(len(text))]
        return out

    def decode(self, ids, **kwargs):
        return "".join(self.replace.get(chr(i), chr(i)) for i in ids)


TOK = CharTokenizer()


def episode(n_lines: int, line_len: int = 9, title: str = "タイトル") -> str:
    """「タイトル + 空行 + 本文」の合成文。本文は n_lines 行、各行は字下げ + line_len 文字。"""
    body = "\n".join("　" + chr(0x3042 + i % 40) * line_len for i in range(n_lines))
    return f"{title}\n\n{body}\n"


def pieces(text, chunks):
    return [text[c.char_start: c.char_end] for c in chunks]


def test_chunks_fit_start_at_lines_and_cover_text():
    text = episode(60)  # 約600文字
    chunks = chunk_episode(text, TOK, budget=100, overlap=20, min_fill=0.5)
    ps = pieces(text, chunks)
    assert all(c.n_tokens <= 100 for c in chunks)
    assert all(not c.hard_cut for c in chunks)
    # 2つ目以降のチャンクは行の頭から始まる。
    assert all(text[c.char_start - 1] == "\n" for c in chunks[1:])
    # 重なりは上限以内で、つなぐと元の文になる。
    assert all(0 < c.overlap <= 20 for c in chunks[1:])
    rebuilt = ps[0]
    for c, p in zip(chunks[1:], ps[1:]):
        rebuilt += p[c.overlap:]
    assert rebuilt == text


def test_chunk_end_is_last_line_start_in_range():
    text = episode(60, line_len=8)
    c = chunk_episode(text, TOK, budget=100, overlap=20, min_fill=0.5)[0]
    # 各行は字下げと改行を含めて10文字。タイトル行と空行のあと、行の頭は 6, 16, 26, … にある。
    # 範囲 [50, 100] で最も後ろの行の頭は 96。
    assert c.char_end == 96


def test_eos_and_title_only_where_expected():
    text = episode(60, title="見出し")
    chunks = chunk_episode(text, TOK, budget=100, overlap=20, min_fill=0.5)
    assert [c.eos for c in chunks] == [False] * (len(chunks) - 1) + [True]
    ps = pieces(text, chunks)
    assert ps[0].startswith("見出し\n\n")
    assert all("見出し" not in p for p in ps[1:])


def test_short_episode_is_one_chunk():
    text = episode(3)
    chunks = chunk_episode(text, TOK, budget=100, overlap=20, min_fill=0.5)
    assert len(chunks) == 1 and chunks[0].eos and pieces(text, chunks) == [text]


def test_hard_cut_when_line_longer_than_budget():
    text = "題\n\n　" + "あ" * 250 + "\n"
    chunks = chunk_episode(text, TOK, budget=100, overlap=20, min_fill=0.5)
    assert chunks[0].hard_cut and chunks[0].n_tokens == 100
    assert all(c.n_tokens <= 100 for c in chunks)
    assert chunks[-1].eos


def test_overlap_must_be_smaller_than_search_range():
    with pytest.raises(ValueError):
        chunk_episode(episode(60), TOK, budget=100, overlap=60, min_fill=0.5)


def test_roundtrip_reports_character_kinds():
    assert roundtrip_diff(TOK, "　猫。") is None
    lost, added = roundtrip_diff(CharTokenizer({"　": " ", "…": ""}), "　猫……。")
    assert lost == {"U+3000 IDEOGRAPHIC SPACE": 1, "U+2026 HORIZONTAL ELLIPSIS": 2}
    assert added == {"U+0020 SPACE": 1}


def test_select_val_spread_tail_and_short_skip():
    lengths = [5000] * 100
    picked = select_val(lengths, 0.1, 2000, "spread")
    assert picked == [6, 16, 26, 36, 46, 56, 66, 76, 86, 96]  # 均等で、最初と最後の話を避ける
    assert select_val(lengths, 0.1, 2000, "spread") == picked  # 毎回同じ
    lengths[15] = 100  # 16話目が短い → 近くの長い話に替わる
    assert 16 not in select_val(lengths, 0.1, 2000, "spread")
    assert select_val(lengths, 0.1, 2000, "tail") == list(range(91, 101))


def make_cfg(val):
    cfg = {"val_episodes": val, "overlap_tokens": 20, "min_fill": 0.5, "short_chunk_tokens": 30}
    train_cfg = {"training": {"max_seq_len": 102, "per_device_batch_size": 1,
                              "gradient_accumulation_steps": 4, "epochs": 2}}
    return cfg, train_cfg


def test_build_splits_by_episode_without_crossing():
    texts = [episode(30, title=f"話{i}") for i in range(1, 6)]
    meta = [{"index": i, "file": f"{i:04d}.txt"} for i in range(1, 6)]
    cfg, train_cfg = make_cfg([2, 4])
    rows, stats = build(meta, texts, TOK, cfg, train_cfg, {"title": "架空", "author": "誰か"})
    assert {r["episode"] for r in rows["val"]} == {2, 4}
    assert {r["episode"] for r in rows["train"]} == {1, 3, 5}
    # チャンクは話をまたがない：各チャンクの文字列は、その話の文字列の一部。
    for r in rows["train"] + rows["val"]:
        assert r["text"] in texts[r["episode"] - 1]
    assert stats["EOS 付きのチャンク"] == 5
    assert stats["チャンクの最大長（BOS/EOS を含む）"] <= 102
    assert stats["トークナイザの往復検査"]["decode(encode(text)) が元と違う話"] == 0


def test_build_requires_val_list():
    cfg, train_cfg = make_cfg([])
    with pytest.raises(SystemExit):
        build([{"index": 1}], ["題\n\n本文\n"], TOK, cfg, train_cfg, {})
