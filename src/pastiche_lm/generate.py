"""続き生成の CLI（フェーズ4、SPEC 7.1）。

  uv run python -m pastiche_lm.generate --adapter outputs/full/best --prompt-file my_story.txt
  cat my_story.txt | uv run python -m pastiche_lm.generate --no-adapter        # ベースモデルだけ（比較用）

入力の準備：
- 学習データと同じ正規化（行末の空白、空白だけの行など）をかけ、設定に従って半角英数字を全角にする。
  学習データと表記を揃えた方が、モデルが作品の文体として続けやすいため。
- 長い入力は末尾の max_context_tokens 分だけを使う。切る位置は行の頭に合わせ、文の途中から始めない。
- 先頭に BOS を付ける（学習時と同じ形）。モデルは話の終わりで EOS を出すことを学習しているので、
  EOS が出たら生成を止める。

生成文には作品由来の文が混じり得るので、--out で保存する先は outputs/ などの gitignore された場所にする。
--quiet を付けると、生成文を端末に出さない（速度などの数値だけを出す）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from pastiche_lm import cuda_env
from pastiche_lm.config import load_config, resolve_path
from pastiche_lm.preprocess.normalize import normalize_lines

# torch を import する前に、GPU のメモリ確保の設定を環境変数に入れる。
cuda_env.setup()


def to_fullwidth_alnum(text: str) -> str:
    """半角の英数字（0-9, A-Z, a-z）だけを全角にする。記号や空白は変えない（NFKC の逆変換はしない）。"""
    return "".join(chr(ord(c) + 0xFEE0) if c.isascii() and c.isalnum() else c for c in text)


def prepare_prompt(text: str, tok, max_context_tokens: int, fullwidth: bool) -> tuple[list[int], str, bool]:
    """入力を整えてトークン化する。返り値：(BOS 付きのトークン列, 実際に使った入力の文字列, 末尾だけに切ったか)。"""
    text, _ = normalize_lines(text)
    # 先頭の空行は除き、末尾は「改行で終わるか」だけを元のまま残す。改行で終われば次の段落から、
    # 文の途中で終われば同じ行の続きから書かせたいので、終わり方を変えない。
    ends_with_newline = text.endswith("\n")
    text = text.strip("\n")
    if text and ends_with_newline:
        text += "\n"
    if fullwidth:
        text = to_fullwidth_alnum(text)
    budget = max_context_tokens - 1  # BOS の分
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    truncated = len(ids) > budget
    if truncated:
        lo = len(ids) - budget
        # 範囲内で最初の行の頭から始める（なければ、そのまま末尾 budget トークン）。
        start = next(
            (i for i in range(lo, len(ids))
             if offsets[i][1] > offsets[i][0] and offsets[i][0] > 0 and text[offsets[i][0] - 1] == "\n"),
            lo,
        )
        text = text[offsets[start][0]:]
        ids = tok(text, add_special_tokens=False)["input_ids"][-budget:]
    return [tok.bos_token_id] + ids, text, truncated


def generate_samples(model, tok, prompt_ids: list[int], params: dict, n: int, seed: int,
                     stream: bool = False) -> list[dict]:
    """n 個の候補を作る。候補 i は乱数の種 seed + i で作る（ベースと LoRA を同じ種で比べるため）。"""
    import torch
    from transformers import TextStreamer, set_seed

    input_ids = torch.tensor([prompt_ids], device=model.device)
    out = []
    for i in range(n):
        set_seed(seed + i)
        streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True) if stream else None
        if stream and n > 1:
            print(f"\n===== 候補 {i + 1} =====", flush=True)
        t0 = time.time()
        with torch.no_grad():
            gen = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                do_sample=True,
                temperature=params["temperature"],
                top_p=params["top_p"],
                repetition_penalty=params["repetition_penalty"],
                max_new_tokens=params["max_new_tokens"],
                eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,
                streamer=streamer,
            )
        sec = time.time() - t0
        new = gen[0, input_ids.shape[1]:].tolist()
        out.append({
            "text": tok.decode(new, skip_special_tokens=True),
            "tokens": len(new),
            "seconds": round(sec, 1),
            "ended_with_eos": bool(new) and new[-1] == tok.eos_token_id,
            "seed": seed + i,
        })
    return out


def main() -> None:
    gcfg = load_config("generate")["generation"]
    p = argparse.ArgumentParser(description="小説の続きを生成する")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--adapter", help="LoRA アダプタのディレクトリ（例：outputs/full/best）")
    src.add_argument("--no-adapter", action="store_true", help="ベースモデルだけで生成する（比較用）")
    p.add_argument("--prompt-file", help="入力のテキストファイル（省略すると標準入力）")
    p.add_argument("--max-new-tokens", type=int, default=gcfg["max_new_tokens"])
    p.add_argument("--temperature", type=float, default=gcfg["temperature"])
    p.add_argument("--top-p", type=float, default=gcfg["top_p"])
    p.add_argument("--repetition-penalty", type=float, default=gcfg["repetition_penalty"])
    p.add_argument("--num-samples", type=int, default=gcfg["num_samples"])
    p.add_argument("--seed", type=int, default=gcfg["seed"])
    p.add_argument("--max-context-tokens", type=int, default=gcfg["max_context_tokens"])
    p.add_argument("--out", help="入力と生成結果を保存するファイル")
    p.add_argument("--quiet", action="store_true", help="生成文を端末に出さない（数値だけ出す）")
    a = p.parse_args()

    from pastiche_lm.modeling import load_for_inference

    text = open(a.prompt_file, encoding="utf-8").read() if a.prompt_file else sys.stdin.read()
    tok, model = load_for_inference(load_config("train_qlora"), None if a.no_adapter else str(resolve_path(a.adapter)))
    prompt_ids, used, truncated = prepare_prompt(text, tok, a.max_context_tokens, gcfg["prompt_fullwidth_alnum"])
    params = {"temperature": a.temperature, "top_p": a.top_p,
              "repetition_penalty": a.repetition_penalty, "max_new_tokens": a.max_new_tokens}
    samples = generate_samples(model, tok, prompt_ids, params, a.num_samples, a.seed, stream=not a.quiet)

    if a.out:
        lines = [f"# 入力（{len(prompt_ids)} トークン{'、末尾だけを使用' if truncated else ''}）", used, ""]
        for i, s in enumerate(samples, 1):
            lines += [f"# 候補 {i}（{s['tokens']} トークン、{s['seconds']} 秒、seed {s['seed']}）", s["text"], ""]
        out = resolve_path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines), encoding="utf-8")
    # 数値だけを標準エラーに出す（--quiet でも出る）。
    summary = {
        "アダプタ": "なし" if a.no_adapter else a.adapter,
        "入力のトークン数": len(prompt_ids),
        "末尾だけを使用": truncated,
        "候補": [{k: s[k] for k in ("tokens", "seconds", "ended_with_eos", "seed")} for s in samples],
        "1秒あたりのトークン数": round(sum(s["tokens"] for s in samples) / max(1e-9, sum(s["seconds"] for s in samples)), 1),
    }
    print("\n" + json.dumps(summary, ensure_ascii=False), file=sys.stderr)


if __name__ == "__main__":
    main()
