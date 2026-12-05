"""評価（フェーズ4、SPEC 8章）：perplexity の比較、生成の読み比べ、丸暗記の検査。

  uv run python -m pastiche_lm.evaluate scenes                 # val の話から評価用の場面を切り出す
  uv run python -m pastiche_lm.evaluate all --name full        # perplexity・生成の比較・丸暗記の検査

- ベースと LoRA の比較は、同じモデルを1回だけ読み込み、LoRA を一時的に外して行う（modeling.base_mode）。
- (B) 作中の場面は val の話だけから切り出す。train の話を入力にすると、学習で丸暗記した本文が
  そのまま出てくるだけで、続きを書く力を測れないため（SPEC 8.3）。
- 結果のうち数値だけのもの（perplexity.md / .csv、memorization.json）は共有してよい。
  生成文や作品の文を含むもの（compare_*.md、generations.jsonl、memorization_detail.md）は
  outputs/ の中だけに置き、作業者が自分で開いて読む。端末には数値だけを出す。
"""

from __future__ import annotations

import argparse
import bisect
import json
import math
import time
from pathlib import Path

from pastiche_lm import cuda_env
from pastiche_lm.config import load_config, resolve_path

cuda_env.setup()


# ---------------------------------------------------------------------------
# (B) 作中の場面の切り出し
# ---------------------------------------------------------------------------


def cut_scenes(text: str, tok, cuts: list[float], prompt_tokens: int, answer_tokens: int) -> list[dict]:
    """1話から、切る位置ごとに (入力, 正解) を作る。境目はすべて行の頭にする。"""
    from pastiche_lm.build_dataset import line_start_tokens

    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    n = len(offsets)
    starts = line_start_tokens(text, offsets)
    if not starts:
        return []

    def char_at(i: int) -> int:
        return 0 if i <= 0 else (offsets[i][0] if i < n else len(text))

    scenes = []
    for frac in cuts:
        k = bisect.bisect_left(starts, round(frac * n))
        if k >= len(starts):
            continue
        cut = starts[k]
        # 入力：切る位置の前 prompt_tokens 以内で、最初の行の頭から（話の冒頭に届くなら冒頭から）。
        lo = cut - prompt_tokens
        p = 0 if lo <= 0 else next((s for s in starts[bisect.bisect_left(starts, lo):] if s < cut), cut)
        # 正解：切る位置の後 answer_tokens 以内で、最後の行の頭まで（話の終わりに届くなら終わりまで）。
        hi = cut + answer_tokens
        if hi >= n:
            e = n
        else:
            j = bisect.bisect_right(starts, hi) - 1
            e = starts[j] if starts[j] > cut else hi
        prompt, answer = text[char_at(p): char_at(cut)], text[char_at(cut): char_at(e)]
        if prompt.strip() and answer.strip():
            scenes.append({"cut": frac, "prompt": prompt, "answer": answer,
                           "prompt_tokens": cut - p, "answer_tokens": e - cut})
    return scenes


def build_scenes(ecfg: dict, tok) -> list[dict]:
    from pastiche_lm.build_dataset import load_episodes

    dcfg = load_config("data")["dataset"]
    meta, texts = load_episodes(dcfg)
    val = set(dcfg["val_episodes"])
    out = []
    for m, t in zip(meta, texts):
        if m["index"] not in val:
            continue
        for s in cut_scenes(t, tok, ecfg["scene_cuts"], ecfg["scene_prompt_tokens"], ecfg["scene_answer_tokens"]):
            out.append({"id": f"{m['index']:04d}-{s['cut']}", "episode": m["index"], **s})
    return out


# ---------------------------------------------------------------------------
# perplexity
# ---------------------------------------------------------------------------


def scene_example(prompt: str, answer: str, tok) -> dict:
    """[BOS] + 入力 + 正解。損失は正解の部分だけで計算する（入力の部分は labels = -100）。"""
    p = [tok.bos_token_id] + tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(answer, add_special_tokens=False)["input_ids"]
    return {"input_ids": p + a, "labels": [-100] * len(p) + a}


def weighted_nll(results: list[tuple[float, int]]) -> dict:
    """(1件の平均損失, 正解のトークン数) のリストから、トークン数で重み付けした平均と perplexity を出す。

    チャンクごとの平均をそのまま平均すると、短いチャンクの重みが大きくなりすぎるため。
    """
    n = sum(c for _, c in results)
    nll = sum(loss * c for loss, c in results) / n if n else float("nan")
    return {"loss": round(nll, 4), "perplexity": round(math.exp(nll), 2), "tokens": n, "examples": len(results)}


def eval_nll(model, examples: list[dict]) -> dict:
    import torch

    results = []
    with torch.no_grad():
        for ex in examples:
            ids = torch.tensor([ex["input_ids"]], device=model.device)
            labels = torch.tensor([ex["labels"]], device=model.device)
            loss = model(input_ids=ids, labels=labels).loss.item()
            # モデルの中で1つずらして比べるので、正解として数えるのは2番目以降の -100 でない位置。
            count = int((labels[0, 1:] != -100).sum())
            results.append((loss, count))
    return weighted_nll(results)


def markdown_table(headers: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 丸暗記の検査（SPEC 8.2）
# ---------------------------------------------------------------------------


class MemorizationIndex:
    """学習データの、min_chars 文字のすべての区間のハッシュを集めた索引。

    生成文の同じ長さの区間が索引にあれば、学習データと一致している。ハッシュの衝突（別の文字列が
    同じ値になる）に備えて、見つかったら元の文字列と実際に比べて確かめる。
    """

    def __init__(self, texts: list[str], min_chars: int):
        self.k = min_chars
        self.texts = texts
        self.index: dict[int, tuple[int, int]] = {}
        for ti, t in enumerate(texts):
            for i in range(len(t) - self.k + 1):
                self.index.setdefault(hash(t[i: i + self.k]), (ti, i))

    def _hit(self, s: str) -> bool:
        loc = self.index.get(hash(s))
        if loc is None:
            return False
        ti, i = loc
        return self.texts[ti][i: i + self.k] == s

    def check(self, text: str) -> dict:
        """一致の数（連続した一致を1つと数える）、最長の一致の文字数、一致した文字の割合。"""
        k = self.k
        hits = [i for i in range(len(text) - k + 1) if self._hit(text[i: i + k])]
        spans: list[list[int]] = []
        for i in hits:
            if spans and i <= spans[-1][1]:
                spans[-1][1] = i + k
            else:
                spans.append([i, i + k])
        covered = sum(e - s for s, e in spans)
        return {
            "matches": len(spans),
            "longest": max((e - s for s, e in spans), default=0),
            "covered_ratio": round(covered / len(text), 4) if text else 0.0,
            "spans": spans,
        }


def train_texts() -> list[str]:
    from pastiche_lm.build_dataset import load_episodes

    dcfg = load_config("data")["dataset"]
    meta, texts = load_episodes(dcfg)
    val = set(dcfg["val_episodes"])
    return [t for m, t in zip(meta, texts) if m["index"] not in val]


def run_memorization(ecfg: dict, out_dir: Path) -> dict:
    gens = [json.loads(ln) for ln in (out_dir / "generations.jsonl").read_text(encoding="utf-8").splitlines() if ln]
    idx = MemorizationIndex(train_texts(), ecfg["memorization_min_chars"])
    rows, detail = [], ["# 丸暗記の検査：学習データと一致した部分（作業者の確認用。outputs/ の外に出さない）", ""]
    for g in gens:
        r = idx.check(g["text"])
        warn = r["covered_ratio"] >= ecfg["memorization_warn_ratio"] or r["longest"] >= ecfg["memorization_warn_chars"]
        rows.append({"id": g["id"], "model": g["model"], "chars": len(g["text"]), "matches": r["matches"],
                     "longest": r["longest"], "covered_ratio": r["covered_ratio"], "warning": warn})
        for s, e in r["spans"]:
            detail += [f"## {g['id']} / {g['model']}（{e - s} 文字）", g["text"][s:e], ""]
    summary = {
        "検査した生成文": len(rows),
        f"{ecfg['memorization_min_chars']} 文字以上の一致がある生成文": {
            m: sum(1 for r in rows if r["model"] == m and r["matches"]) for m in ("base", "lora")},
        "最長の一致（文字）": {m: max((r["longest"] for r in rows if r["model"] == m), default=0) for m in ("base", "lora")},
        "一致した文字の割合（平均）": {
            m: round(sum(r["covered_ratio"] for r in rows if r["model"] == m) / max(1, sum(r["model"] == m for r in rows)), 4)
            for m in ("base", "lora")},
        "警告（過学習の兆候）": [f"{r['id']}/{r['model']}" for r in rows if r["warning"]],
        "生成文ごと": rows,
    }
    (out_dir / "memorization.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "memorization_detail.md").write_text("\n".join(detail) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# 全体
# ---------------------------------------------------------------------------


def run_ppl(model, tok, out_dir: Path, scenes: list[dict]) -> dict:
    from pastiche_lm.modeling import base_mode
    from pastiche_lm.train import tokenize_chunk

    tcfg = load_config("train_qlora")
    val_path = resolve_path(load_config("data")["dataset"]["output_dir"]) / "val.jsonl"
    val = [json.loads(ln) for ln in val_path.read_text(encoding="utf-8").splitlines() if ln]
    sets = {
        "全 val（チャンク）": [tokenize_chunk(r["text"], r["eos"], tok, tcfg["training"]["max_seq_len"]) for r in val],
        "作中の場面（正解の部分だけ）": [scene_example(s["prompt"], s["answer"], tok) for s in scenes],
    }
    res = {}
    for name, exs in sets.items():
        if not exs:
            continue
        t0 = time.time()
        with base_mode(model):
            b = eval_nll(model, exs)
        lo = eval_nll(model, exs)
        res[name] = {"base": b, "lora": lo, "seconds": round(time.time() - t0, 1)}
        print(f"[ppl] {name}: base {b['perplexity']} → LoRA {lo['perplexity']}（{b['tokens']} トークン）", flush=True)
    rows = [[k, v["base"]["examples"], v["base"]["tokens"], v["base"]["loss"], v["lora"]["loss"],
             v["base"]["perplexity"], v["lora"]["perplexity"],
             f"{100 * (1 - v['lora']['perplexity'] / v['base']['perplexity']):.1f}%"] for k, v in res.items()]
    headers = ["データ", "件数", "トークン数", "loss（ベース）", "loss（LoRA）", "PPL（ベース）", "PPL（LoRA）", "PPL の減少"]
    (out_dir / "perplexity.md").write_text("# perplexity の比較（ベース vs LoRA）\n\n" + markdown_table(headers, rows),
                                          encoding="utf-8")
    (out_dir / "perplexity.csv").write_text(
        "\n".join(",".join(str(c) for c in r) for r in [headers] + rows) + "\n", encoding="utf-8")
    return res


def run_compare(model, tok, ecfg: dict, out_dir: Path, scenes: list[dict]) -> dict:
    from pastiche_lm.extract.pdf_text import pick_even
    from pastiche_lm.generate import generate_samples, prepare_prompt
    from pastiche_lm.modeling import base_mode

    gcfg = load_config("generate")["generation"]
    params = {k: gcfg[k] for k in ("temperature", "top_p", "repetition_penalty", "max_new_tokens")}
    items = []
    pdir = resolve_path(ecfg["prompts_dir"])
    for f in sorted(pdir.glob("*.txt")):
        items.append(("own", f.stem, f.read_text(encoding="utf-8"), None, gcfg["max_new_tokens"]))
    if not any(kind == "own" for kind, *_ in items):
        print("[compare] prompts_own/ に入力がないので、(A) 自作冒頭の比較は飛ばします", flush=True)
    for i in pick_even(list(range(len(scenes))), ecfg["scene_generate_count"]):
        s = scenes[i]
        items.append(("scene", s["id"], s["prompt"], s["answer"], ecfg["scene_max_new_tokens"]))

    gens, docs = [], {"own": ["# (A) 自作冒頭：ベース vs LoRA", ""], "scene": ["# (B) 作中の場面：ベース vs LoRA", ""]}
    for kind, iid, prompt, answer, max_new in items:
        ids, used, _ = prepare_prompt(prompt, tok, gcfg["max_context_tokens"], gcfg["prompt_fullwidth_alnum"])
        p = dict(params, max_new_tokens=max_new)
        with base_mode(model):
            b = generate_samples(model, tok, ids, p, 1, gcfg["seed"])[0]
        lo = generate_samples(model, tok, ids, p, 1, gcfg["seed"])[0]
        for name, s in (("base", b), ("lora", lo)):
            gens.append({"kind": kind, "id": iid, "model": name, **s})
        d = docs[kind]
        d += [f"## {iid}", "", "### 入力" + ("（末尾）" if kind == "scene" else ""),
              used[-400:] if kind == "scene" else used, ""]
        if answer is not None:
            d += ["### 正解（原文の続き）", answer, ""]
        d += [f"### ベース（{b['tokens']} トークン、{b['seconds']} 秒、EOS {b['ended_with_eos']}）", b["text"], "",
              f"### LoRA（{lo['tokens']} トークン、{lo['seconds']} 秒、EOS {lo['ended_with_eos']}）", lo["text"], "", "---", ""]
        print(f"[compare] {kind} {iid}: base {b['tokens']} トークン / LoRA {lo['tokens']} トークン", flush=True)

    with open(out_dir / "generations.jsonl", "w", encoding="utf-8") as f:
        for g in gens:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    for kind, d in docs.items():
        (out_dir / f"compare_{kind}.md").write_text("\n".join(d) + "\n", encoding="utf-8")
    toks = sum(g["tokens"] for g in gens)
    secs = sum(g["seconds"] for g in gens)
    return {
        "生成した数": {k: sum(1 for g in gens if g["kind"] == k) for k in ("own", "scene")},
        "EOS で終わった数": {m: sum(1 for g in gens if g["model"] == m and g["ended_with_eos"]) for m in ("base", "lora")},
        "1秒あたりのトークン数": round(toks / secs, 1) if secs else 0,
        "生成の合計秒数": round(secs, 1),
    }


def main() -> None:
    ecfg = load_config("generate")["evaluation"]
    p = argparse.ArgumentParser(description="評価：perplexity・生成の比較・丸暗記の検査")
    p.add_argument("command", choices=["scenes", "ppl", "compare", "memorization", "all"])
    p.add_argument("--name", default="full", help="結果の出力先 outputs/eval/<name>")
    p.add_argument("--adapter", default=ecfg["adapter"])
    a = p.parse_args()

    out_dir = resolve_path(ecfg["output_dir"]) / a.name
    out_dir.mkdir(parents=True, exist_ok=True)
    scene_path = resolve_path(ecfg["scene_output"])
    report: dict = {}

    if a.command == "scenes":
        from pastiche_lm.modeling import load_tokenizer

        tok = load_tokenizer(load_config("train_qlora")["model"])
        scenes = build_scenes(ecfg, tok)
        scene_path.parent.mkdir(parents=True, exist_ok=True)
        with open(scene_path, "w", encoding="utf-8") as f:
            for s in scenes:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
        pt = [s["prompt_tokens"] for s in scenes]
        at = [s["answer_tokens"] for s in scenes]
        report = {"場面の数": len(scenes), "話の数": len({s["episode"] for s in scenes}),
                  "入力のトークン数 min/max": [min(pt), max(pt)], "正解のトークン数 min/max": [min(at), max(at)],
                  "出力": str(scene_path)}
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    if a.command == "memorization":
        print(json.dumps({k: v for k, v in run_memorization(ecfg, out_dir).items() if k != "生成文ごと"},
                         ensure_ascii=False, indent=2))
        return

    if not scene_path.exists():
        raise SystemExit(f"{scene_path} がありません。先に `evaluate scenes` を実行してください。")
    scenes = [json.loads(ln) for ln in scene_path.read_text(encoding="utf-8").splitlines() if ln]

    from pastiche_lm.modeling import load_for_inference

    adapter = resolve_path(a.adapter)
    print(f"アダプタ: {adapter}  出力先: {out_dir}", flush=True)
    tok, model = load_for_inference(load_config("train_qlora"), str(adapter))
    if a.command in ("ppl", "all"):
        report["perplexity"] = run_ppl(model, tok, out_dir, scenes)
    if a.command in ("compare", "all"):
        report["生成"] = run_compare(model, tok, ecfg, out_dir, scenes)
    if a.command == "all":
        m = run_memorization(ecfg, out_dir)
        report["丸暗記の検査"] = {k: v for k, v in m.items() if k != "生成文ごと"}

    import torch

    report["VRAM ピーク（割り当て）GiB"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    # 数値だけを表示する（生成文は compare_*.md にあり、作業者が自分で開いて読む）。
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
