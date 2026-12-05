"""学習データの構築：チャンク分割と train/val 分割（フェーズ2、SPEC 5.4）。

- train/val は話の単位で分ける。同じ話が両方に入ると、val の本文を学習で見たことになり、
  val loss が実力より良く見えてしまうため。val の話は全体から均等な間隔で散らして選び、
  番号を configs/data.yaml に固定して、何度作り直しても同じ分割になるようにする。
- チャンクは話の中だけで作り、話をまたがない。またぐと、関係のない2つの話を続けて読む
  ことを学習してしまう。重なり（オーバーラップ）も同じ話の中だけなので、train と val の
  間で本文が漏れることもない。
- チャンクの終わりは行の頭（このデータでは1行が1段落）で切る。文の途中で切ると、
  途中から始まる不自然な文を学習するため。範囲内で最も後ろの行の頭を選び、チャンクをなるべく長くする。
- 話の最後のチャンクには EOS を付ける（学習時に付ける印として eos: true を記録する）。
  生成のときに、話の終わりで止まることを学習させるため。
- チャンクは話のテキストの部分文字列そのものを保存する（トークンを decode した文字列ではない）。
  decode で文字が変わることがあっても、元の文がそのまま残るようにするため。
  そのうえで、トークナイザの往復（encode → decode）で文字が変わらないかを検査して報告する。

本文は端末に出さない。統計（数値）だけを出す。

実行：
  uv run python -m pastiche_lm.build_dataset --select-val   # val の話を選んで番号を表示する
  uv run python -m pastiche_lm.build_dataset                # チャンクを作って保存する
"""

from __future__ import annotations

import argparse
import bisect
import difflib
import json
import math
import unicodedata
from collections import Counter
from dataclasses import dataclass

from pastiche_lm.config import load_config, load_local, resolve_path

# BOS と EOS の分。チャンクの本文はこの分だけ max_seq_len より短くする。
SPECIAL_TOKENS_PER_CHUNK = 2


@dataclass
class Chunk:
    char_start: int
    char_end: int
    eos: bool
    n_tokens: int  # チャンクの文字列を単独でトークン化したときの数（BOS/EOS を除く）
    overlap: int  # 直前のチャンクと重なるトークン数（話の最初のチャンクは 0）
    hard_cut: bool  # 範囲内に行の頭がなく、上限の位置で切った


# ---------------------------------------------------------------------------
# チャンク分割
# ---------------------------------------------------------------------------


def line_start_tokens(text: str, offsets: list[tuple[int, int]]) -> list[int]:
    """行の頭から始まるトークンの番号（0 番を除く）。ここでチャンクを切れる。"""
    return [
        i
        for i, (s, e) in enumerate(offsets)
        if i > 0 and s > 0 and e > s and text[s - 1] == "\n"
    ]


def count_tokens(tok, text: str) -> int:
    return len(tok(text, add_special_tokens=False)["input_ids"])


def chunk_episode(text: str, tok, budget: int, overlap: int, min_fill: float) -> list[Chunk]:
    """1話を、budget トークン以内のチャンクに分ける。

    budget：BOS/EOS を除いた、チャンク本文のトークン数の上限。
    """
    if overlap >= math.ceil(budget * min_fill):
        # 重なりが探す範囲より長いと、次のチャンクの開始が前に進まないことがある。
        raise ValueError("overlap_tokens は max_seq_len × min_fill より小さくしてください")
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    n = len(offsets)
    cands = line_start_tokens(text, offsets)

    def char_at(i: int) -> int:
        return 0 if i == 0 else (offsets[i][0] if i < n else len(text))

    chunks: list[Chunk] = []
    start, prev_end = 0, None
    while True:
        last = n - start <= budget
        if last:
            end, hard = n, False
        else:
            lo, hi = start + math.ceil(budget * min_fill), start + budget
            k = bisect.bisect_right(cands, hi) - 1
            if k >= 0 and cands[k] >= lo:
                end, hard = cands[k], False
            else:
                end, hard = hi, True
        # 単独でトークン化し直すと、境目でトークンの分かれ方が変わり、数が少し増えることがある。
        # 上限を超えたら、終わりを1つ前の行の頭（なければ1トークン前）に戻す。
        while True:
            n_tok = count_tokens(tok, text[char_at(start): char_at(end)])
            if n_tok <= budget:
                break
            last = False
            k = bisect.bisect_left(cands, end) - 1
            end = cands[k] if k >= 0 and cands[k] > start else end - 1
        ov = 0 if prev_end is None else prev_end - start
        chunks.append(Chunk(char_at(start), char_at(end), last, n_tok, ov, hard))
        if last:
            break
        # 次のチャンクは、重なりが overlap 以内になる最初の行の頭から始める。
        k = bisect.bisect_left(cands, max(end - overlap, start + 1))
        start = cands[k] if k < len(cands) and cands[k] < end else end
        prev_end = end
    return chunks


# ---------------------------------------------------------------------------
# val の話の選び方
# ---------------------------------------------------------------------------


def select_val(lengths: list[int], ratio: float, min_tokens: int, mode: str) -> list[int]:
    """val に回す話の番号（1 始まり）を返す。lengths は話ごとのトークン数（番号順）。

    spread：全体を k 等分した各区間の中央の話を選ぶ（最初と最後の話は選ばれにくい）。
    短すぎる話（min_tokens 未満）は、近くの長い話に替える。
    tail：末尾から長い話を k 個選ぶ。
    """
    n = len(lengths)
    k = max(1, round(n * ratio))
    picked: set[int] = set()
    if mode == "tail":
        for i in range(n - 1, -1, -1):
            if len(picked) == k:
                break
            if lengths[i] >= min_tokens:
                picked.add(i)
        return sorted(i + 1 for i in picked)
    if mode != "spread":
        raise ValueError(f"val_mode が不明です: {mode}")
    for j in range(k):
        p = math.floor((j + 0.5) * n / k)
        for d in range(n):
            for q in (p + d, p - d):
                if 0 <= q < n and q not in picked and lengths[q] >= min_tokens:
                    picked.add(q)
                    break
            else:
                continue
            break
    return sorted(i + 1 for i in picked)


# ---------------------------------------------------------------------------
# トークナイザの往復検査
# ---------------------------------------------------------------------------


def char_label(c: str) -> str:
    """文字の種類を、本文を出さずに示す表記（コードポイントと Unicode 名）。"""
    return f"U+{ord(c):04X} {unicodedata.name(c, '(名前なし)')}"


def roundtrip_diff(tok, text: str) -> tuple[Counter, Counter] | None:
    """decode(encode(text)) と text を比べる。同じなら None。

    違うときは (元の文から消えた文字の種類ごとの数, decode で増えた文字の種類ごとの数)。
    違いが出る文字があると、トークン列から本文を正しく復元できないことになる。
    """
    ids = tok(text, add_special_tokens=False)["input_ids"]
    back = tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if back == text:
        return None
    lost: Counter = Counter()
    added: Counter = Counter()
    sm = difflib.SequenceMatcher(None, text, back, autojunk=False)
    for op, a0, a1, b0, b1 in sm.get_opcodes():
        if op == "equal":
            continue
        lost.update(char_label(c) for c in text[a0:a1])
        added.update(char_label(c) for c in back[b0:b1])
    return lost, added


# ---------------------------------------------------------------------------
# 全体
# ---------------------------------------------------------------------------


def load_episodes(cfg: dict) -> tuple[list[dict], list[str]]:
    meta_path = resolve_path(cfg["meta"])
    meta = [json.loads(ln) for ln in meta_path.read_text(encoding="utf-8").splitlines() if ln]
    in_dir = resolve_path(cfg["input_dir"])
    texts = [(in_dir / m["file"]).read_text(encoding="utf-8") for m in meta]
    return meta, texts


def _dist(values: list[int]) -> list[int]:
    if not values:
        return [0] * 5
    v = sorted(values)

    def p(q):
        return v[min(len(v) - 1, int(len(v) * q / 100))]

    return [v[0], p(10), p(50), p(90), v[-1]]


def build(meta, texts, tok, cfg: dict, train_cfg: dict, work: dict) -> tuple[dict, dict]:
    """チャンクを作り、(分割ごとの行のリスト, 統計) を返す。"""
    val_ids = set(cfg["val_episodes"])
    all_ids = {m["index"] for m in meta}
    if not val_ids:
        raise SystemExit(
            "configs/data.yaml の dataset.val_episodes が空です。"
            "--select-val で選び、表示された番号を書いてください。"
        )
    unknown = val_ids - all_ids
    if unknown:
        raise SystemExit(f"val_episodes に存在しない話の番号があります: {sorted(unknown)}")

    max_len = train_cfg["training"]["max_seq_len"]
    budget = max_len - SPECIAL_TOKENS_PER_CHUNK
    rows: dict[str, list[dict]] = {"train": [], "val": []}
    tokens = Counter()
    chars = Counter()
    episodes = Counter()
    overlaps: list[int] = []
    rt_lost: Counter = Counter()
    rt_added: Counter = Counter()
    rt_episodes = 0
    for m, text in zip(meta, texts):
        split = "val" if m["index"] in val_ids else "train"
        episodes[split] += 1
        tokens[split] += count_tokens(tok, text)
        chars[split] += len(text)
        diff = roundtrip_diff(tok, text)
        if diff:
            rt_episodes += 1
            rt_lost.update(diff[0])
            rt_added.update(diff[1])
        for j, c in enumerate(chunk_episode(text, tok, budget, cfg["overlap_tokens"], cfg["min_fill"])):
            if j > 0:
                overlaps.append(c.overlap)
            rows[split].append({
                "text": text[c.char_start: c.char_end],
                "eos": c.eos,
                "episode": m["index"],
                "chunk": j,
                "n_tokens": c.n_tokens,
                "hard_cut": c.hard_cut,
                "work": work.get("title"),
                "author": work.get("author"),
            })

    # 検査：train と val が話を共有しない。すべての話がどちらかに入っている。
    seen = {s: {r["episode"] for r in rows[s]} for s in rows}
    assert not (seen["train"] & seen["val"]), "train と val に同じ話が入っています"
    assert seen["train"] | seen["val"] == all_ids, "どちらにも入っていない話があります"

    all_rows = rows["train"] + rows["val"]
    n_tok = [r["n_tokens"] for r in all_rows]
    assert max(n_tok) <= budget, "上限を超えるチャンクがあります"
    t = train_cfg["training"]
    per_step = t["per_device_batch_size"] * t["gradient_accumulation_steps"]
    steps = math.ceil(len(rows["train"]) / per_step)
    stats = {
        "max_seq_len（BOS/EOS を含む）": max_len,
        "話の数": dict(episodes),
        "文字数": dict(chars),
        "トークン数（BOS/EOS を除く）": dict(tokens),
        "val の割合（トークン数）": round(tokens["val"] / max(1, sum(tokens.values())), 4),
        "val の話（番号）": sorted(val_ids),
        "チャンク数": {s: len(r) for s, r in rows.items()},
        "チャンクのトークン数 min/p10/p50/p90/max（BOS/EOS を除く）": _dist(n_tok),
        "チャンクの最大長（BOS/EOS を含む）": max(n_tok) + SPECIAL_TOKENS_PER_CHUNK,
        "EOS 付きのチャンク": sum(r["eos"] for r in all_rows),
        "重なりのトークン数 min/p10/p50/p90/max": _dist(overlaps),
        "重なりのないつなぎ目": sum(1 for o in overlaps if o == 0),
        "行の頭がなく上限で切ったチャンク": sum(r["hard_cut"] for r in all_rows),
        f"{cfg['short_chunk_tokens']} トークン未満のチャンク": sum(1 for x in n_tok if x < cfg["short_chunk_tokens"]),
        "学習のステップ数の見積もり": {
            "1エポックあたり": steps,
            "合計": steps * t["epochs"],
            "1ステップのチャンク数": per_step,
        },
        "トークナイザの往復検査": {
            "decode(encode(text)) が元と違う話": rt_episodes,
            "元の文から消えた文字（種類ごとの数）": dict(rt_lost.most_common()),
            "decode で増えた文字（種類ごとの数）": dict(rt_added.most_common()),
        },
    }
    return rows, stats


def main() -> None:
    from pastiche_lm.modeling import load_tokenizer  # torch を読み込むので、使うときだけ読む

    parser = argparse.ArgumentParser(description="学習データ（チャンク）を作る")
    parser.add_argument("--select-val", action="store_true", help="val の話を選んで番号を表示する（保存はしない）")
    args = parser.parse_args()

    cfg = load_config("data")["dataset"]
    train_cfg = load_config("train_qlora")
    tok = load_tokenizer(train_cfg["model"])
    meta, texts = load_episodes(cfg)

    if args.select_val:
        lengths = [count_tokens(tok, t) for t in texts]
        picked = select_val(lengths, cfg["val_ratio"], cfg["val_min_tokens"], cfg["val_mode"])
        val_tok = sum(lengths[i - 1] for i in picked)
        print(f"val の話（{len(picked)} / {len(meta)} 話、トークン数の割合 {val_tok / sum(lengths):.4f}）:")
        print(json.dumps(picked))
        print("この番号を configs/data.yaml の dataset.val_episodes に書いてください。")
        return

    rows, stats = build(meta, texts, tok, cfg, train_cfg, load_local().get("work") or {})
    out_dir = resolve_path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for split, rs in rows.items():
        with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = json.dumps(stats, ensure_ascii=False, indent=2)
    (out_dir / "stats.json").write_text(report, encoding="utf-8")
    # 本文は表示しない。統計だけを出す。
    print(report)
    print(f"出力: {out_dir}/train.jsonl, val.jsonl, stats.json")


if __name__ == "__main__":
    main()
