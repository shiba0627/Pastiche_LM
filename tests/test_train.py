"""学習の前処理と集計のテスト（GPU とモデルは使わない）。合成文と偽のトークナイザだけを使う。"""

import pytest

from pastiche_lm.train import Collator, StepStats, estimate_full_minutes, select_eval_subset, tokenize_chunk

BOS, EOS, PAD = 1, 2, 4


class FakeTokenizer:
    bos_token_id, eos_token_id, pad_token_id = BOS, EOS, PAD

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [100 + (ord(c) % 50) for c in text]}


TOK = FakeTokenizer()


def test_tokenize_adds_bos_and_eos_only_when_last():
    mid = tokenize_chunk("あいう", False, TOK, 16)
    last = tokenize_chunk("あいう", True, TOK, 16)
    assert mid["input_ids"][0] == BOS and EOS not in mid["input_ids"]
    assert last["input_ids"][0] == BOS and last["input_ids"][-1] == EOS
    assert len(last["input_ids"]) == 5  # BOS + 3文字 + EOS
    assert last["labels"] == last["input_ids"]


def test_tokenize_rejects_too_long():
    with pytest.raises(ValueError):
        tokenize_chunk("あ" * 10, True, TOK, 11)  # BOS + 10 + EOS = 12 > 11


def test_collator_pads_and_masks():
    a = tokenize_chunk("あいう", True, TOK, 16)
    b = tokenize_chunk("あ", False, TOK, 16)
    batch = Collator(PAD)([a, b])
    assert batch["input_ids"].shape == (2, 5)
    assert batch["input_ids"][1].tolist()[2:] == [PAD, PAD, PAD]
    assert batch["labels"][1].tolist()[2:] == [-100, -100, -100]
    assert batch["attention_mask"][1].tolist() == [1, 1, 0, 0, 0]
    # パディングのない行は、EOS も含めてそのまま正解になる。
    assert batch["labels"][0].tolist() == a["input_ids"]


def test_eval_subset_is_even_and_deterministic():
    idx = select_eval_subset(140, 40)
    assert len(idx) == 40 and idx[0] == 0 and idx[-1] == 139
    assert idx == sorted(set(idx)) and idx == select_eval_subset(140, 40)
    assert select_eval_subset(10, 40) == list(range(10))


def test_step_stats_excludes_first_step():
    s = StepStats()
    s.add_step(30.0, 1000)  # 最初のステップ（遅い）は外す
    s.add_step(10.0, 16000)
    s.add_step(10.0, 16000)
    s.eval_seconds += [20.0, 22.0]
    out = s.summary()
    assert out["1秒あたりのトークン数（最初のステップと評価・保存を除く）"] == 1600.0
    assert out["1ステップの秒数（中央値、最初を除く）"] == 10.0
    assert out["評価1回の秒数（サブセット、中央値）"] == 21.0


def test_estimate_full_minutes():
    est = estimate_full_minutes(step_s=10, total_steps=226, eval_steps=20, eval_s=30,
                                full_eval_s=120, save_steps=20, save_s=6)
    assert est["評価の回数"] == 12  # ステップ 0, 20, …, 220
    # 学習 2260 秒 + 評価 360 秒 + 全 val 120 秒 + 保存 72 秒 = 2812 秒
    assert est["合計（分）"] == round(2812 / 60, 1)
