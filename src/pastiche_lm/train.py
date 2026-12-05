"""QLoRA 学習（フェーズ3、SPEC 6章）。

方式：4bit（NF4）に量子化したベースモデルに LoRA を付け、LoRA の重みだけを学習する。
8B モデルを bf16 で全部学習するには VRAM が数十GB要るが、この方式なら 12GB に収まる。

TRL の SFTTrainer ではなく、transformers の Trainer をそのまま使う。データはすでにチャンクに
分けてあり（build_dataset.py）、BOS/EOS の付け方も決まっているので、小さな前処理と collator を
自分で書いた方が、何をしているかを読んで確かめやすいため。

各チャンクは [BOS] + 本文のトークン + （話の最後のチャンクなら [EOS]）にする。
損失は全トークンで計算する（SPEC 6.1）。EOS も正解に含めるので、話の終わりで止まることを学習する。

実行：
  uv run python -m pastiche_lm.train --smoke --run-name smoke          # スモークテスト
  uv run python -m pastiche_lm.train --smoke --resume-check outputs/smoke   # 再開の確認
  uv run python -m pastiche_lm.train --run-name full                   # 本学習（作業者が実行）
  uv run python -m pastiche_lm.train --run-name full --resume-from outputs/full/checkpoint-N
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import shutil
import statistics
import time
from pathlib import Path

from pastiche_lm.config import CONFIG_DIR, load_config, resolve_path

# PyTorch のメモリ確保の設定は、torch を import する前に環境変数で決める必要がある。
# このファイルでは torch を関数の中で import しているので、ここで設定すれば間に合う。
# expandable_segments：確保したメモリの塊を伸ばして使い回し、断片化（空いているのに使えない隙間）を減らす。
# 語彙が約20万あるため出力の計算で大きな一時領域が確保と解放を繰り返し、予約メモリが割り当ての
# 1.5倍以上（14.46 / 9.24 GiB）に膨らんで、GPU の物理メモリ 12GB を超えていた。
# 外から同じ環境変数を指定した場合は、そちらを優先する。
_ALLOC_CONF = load_config("train_qlora")["training"].get("cuda_alloc_conf")
if _ALLOC_CONF:
    os.environ.setdefault("PYTORCH_ALLOC_CONF", _ALLOC_CONF)

GIB = 1024**3


# ---------------------------------------------------------------------------
# データ（GPU なしでテストできる部分）
# ---------------------------------------------------------------------------


def tokenize_chunk(text: str, eos: bool, tok, max_len: int) -> dict:
    """1チャンクを [BOS] + 本文 + （eos なら [EOS]）のトークン列にする。

    このトークナイザは BOS/EOS を自動では付けないので、ここで付ける。
    labels は input_ids と同じ（次のトークンを当てる学習。ずらす処理はモデルの中で行われる）。
    """
    ids = [tok.bos_token_id] + tok(text, add_special_tokens=False)["input_ids"]
    if eos:
        ids.append(tok.eos_token_id)
    if len(ids) > max_len:
        raise ValueError(f"チャンクが max_seq_len を超えています（{len(ids)} > {max_len}）")
    return {"input_ids": ids, "labels": list(ids)}


class Collator:
    """バッチ内の長さを揃える。パディングは pad トークンで埋め、損失の計算からは外す（labels = -100）。

    pad は EOS とは別のトークンなので、EOS を学習から外してしまうことはない。
    """

    def __init__(self, pad_id: int):
        self.pad_id = pad_id

    def __call__(self, features: list[dict]) -> dict:
        import torch

        n = max(len(f["input_ids"]) for f in features)
        batch = {"input_ids": [], "labels": [], "attention_mask": []}
        for f in features:
            k = n - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [self.pad_id] * k)
            batch["labels"].append(f["labels"] + [-100] * k)
            batch["attention_mask"].append([1] * len(f["input_ids"]) + [0] * k)
        return {key: torch.tensor(v) for key, v in batch.items()}


def select_eval_subset(n: int, size: int) -> list[int]:
    """val から評価用のチャンクを均等な間隔で選ぶ。毎回同じものを選ぶので、run どうしで比べられる。"""
    from pastiche_lm.extract.pdf_text import pick_even

    return pick_even(list(range(n)), size)


# ---------------------------------------------------------------------------
# 速度と所要時間の見積もり
# ---------------------------------------------------------------------------


class StepStats:
    """ステップごとの時間とトークン数を集める。評価と保存の時間は別に数える。

    最初のステップは、CUDA の初期化などで遅くなるので、速度の計算から外す。
    """

    def __init__(self):
        self.steps: list[tuple[float, int]] = []  # (秒, そのステップで処理したトークン数)
        self.eval_seconds: list[float] = []
        self.save_seconds: list[float] = []

    def add_step(self, seconds: float, tokens: int) -> None:
        self.steps.append((seconds, tokens))

    def summary(self) -> dict:
        body = self.steps[1:] if len(self.steps) > 1 else self.steps
        secs = sum(s for s, _ in body)
        toks = sum(t for _, t in body)
        return {
            "ステップ数（計測）": len(self.steps),
            "1ステップの秒数（中央値、最初を除く）": round(statistics.median([s for s, _ in body]), 2) if body else 0,
            "1秒あたりのトークン数（最初のステップと評価・保存を除く）": round(toks / secs, 1) if secs else 0,
            "評価1回の秒数（サブセット、中央値）": round(statistics.median(self.eval_seconds), 1) if self.eval_seconds else 0,
            "保存1回の秒数（中央値）": round(statistics.median(self.save_seconds), 1) if self.save_seconds else 0,
        }


def estimate_full_minutes(step_s: float, total_steps: int, eval_steps: int, eval_s: float,
                          full_eval_s: float, save_steps: int, save_s: float) -> dict:
    """本学習の所要時間の見積もり（分）。学習 + 途中の評価（最初の1回を含む）+ 最後の全 val 評価 + 保存。"""
    n_evals = total_steps // eval_steps + 1
    n_saves = total_steps // save_steps + 1
    parts = {
        "学習": step_s * total_steps,
        "途中の評価": eval_s * n_evals,
        "全 val の評価": full_eval_s,
        "保存": save_s * n_saves,
    }
    return {
        "ステップ数": total_steps,
        "評価の回数": n_evals,
        "内訳（分）": {k: round(v / 60, 1) for k, v in parts.items()},
        "合計（分）": round(sum(parts.values()) / 60, 1),
    }


def memory_now() -> dict:
    import psutil
    import torch

    vm = psutil.virtual_memory()
    return {
        "VRAM ピーク（割り当て）GiB": round(torch.cuda.max_memory_allocated() / GIB, 2),
        "VRAM ピーク（予約）GiB": round(torch.cuda.max_memory_reserved() / GIB, 2),
        "RAM（このプロセス）GiB": round(psutil.Process().memory_info().rss / GIB, 2),
        # Linux の ru_maxrss は KiB 単位。モデルの読み込み中の一時的な増加も含む。
        "RAM ピーク（このプロセス）GiB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB, 2),
        "RAM（システム全体の使用量）GiB": round((vm.total - vm.available) / GIB, 2),
    }


def make_callback(stats: StepStats, abort_gib: float | None = None):
    """Trainer のコールバック。1ステップごとに、loss・学習率・速度・メモリを1行で表示する。

    表示は train.log に書かれ、作業者が tail -f で見る。本文は表示しない。
    """
    from transformers import TrainerCallback

    class MetricsCallback(TrainerCallback):
        # 1ステップ（勾配の累積16回分）の時間は「前のできごと（ステップの終わり・評価・保存）の終わり」
        # からこのステップの終わりまでで測る。評価と保存の時間はステップに含めない。
        def __init__(self):
            self.t_last = None
            self.tokens_last = 0
            self.last_step = {}

        def on_train_begin(self, args, state, control, **kw):
            self.t_last = time.time()
            self.tokens_last = state.num_input_tokens_seen

        def on_step_end(self, args, state, control, **kw):
            now = time.time()
            sec = now - self.t_last
            tokens = state.num_input_tokens_seen - self.tokens_last
            stats.add_step(sec, tokens)
            self.last_step = {"秒": round(sec, 1), "tok/s": round(tokens / sec) if sec else 0}
            self.t_last = now
            self.tokens_last = state.num_input_tokens_seen
            self._guard(control)

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            if metrics and "eval_runtime" in metrics:
                stats.eval_seconds.append(metrics["eval_runtime"])
            loss = (metrics or {}).get("eval_loss")
            if loss is not None:
                print(f"[eval] step {state.global_step}  eval_loss {loss:.4f}  ppl {math.exp(loss):.2f}  "
                      f"({metrics.get('eval_runtime', 0):.0f} 秒)", flush=True)
            self.t_last = time.time()

        def on_save(self, args, state, control, **kw):
            if self.t_last is not None:
                stats.save_seconds.append(time.time() - self.t_last)
            print(f"[save] checkpoint-{state.global_step}", flush=True)
            self.t_last = time.time()

        def on_substep_end(self, args, state, control, **kw):
            self._guard(control)

        def _guard(self, control):
            # VRAM の割り当てが GPU の物理メモリを超えると、Windows の共有 GPU メモリ（メインメモリ）に
            # 溢れて、1ステップが何倍も遅くなる。その状態で続けても意味がないので止める。
            import torch

            if abort_gib and torch.cuda.max_memory_allocated() / GIB > abort_gib:
                print(f"[abort] VRAM 割り当てのピークが {abort_gib} GiB を超えたので止めます "
                      f"（{torch.cuda.max_memory_allocated() / GIB:.2f} GiB）", flush=True)
                control.should_training_stop = True
                control.should_epoch_stop = True

        def on_log(self, args, state, control, logs=None, **kw):
            logs = logs or {}
            if "loss" not in logs:
                return
            m = memory_now()
            print(
                f"[train] step {state.global_step}/{state.max_steps}  loss {logs['loss']:.4f}  "
                f"lr {logs.get('learning_rate', 0):.2e}  grad_norm {logs.get('grad_norm', 0):.3f}  "
                f"{self.last_step.get('秒', 0)} 秒  {self.last_step.get('tok/s', 0)} tok/s  "
                f"VRAM {m['VRAM ピーク（割り当て）GiB']}/{m['VRAM ピーク（予約）GiB']} GiB  "
                f"RAM {m['RAM（このプロセス）GiB']} GiB（システム {m['RAM（システム全体の使用量）GiB']} GiB）",
                flush=True,
            )

    return MetricsCallback()


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------


def load_split(path: Path, tok, max_len: int):
    from datasets import load_dataset

    ds = load_dataset("json", data_files=str(path), split="train")
    return ds.map(
        lambda r: tokenize_chunk(r["text"], r["eos"], tok, max_len),
        remove_columns=ds.column_names,
        desc=f"トークン化 {path.name}",
    )


def build_model(cfg: dict):
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    from pastiche_lm.modeling import load_quantized_model

    model = load_quantized_model(cfg["model"], cfg["quantization"])
    # 学習中は過去のトークンの計算結果（KV キャッシュ）を使わない。gradient checkpointing と両立しないため。
    model.config.use_cache = False
    # gradient checkpointing は、途中の計算結果を保存せずに逆伝播で計算し直し、VRAM を大きく節約する
    # （その分だけ遅くなる）。use_reentrant=False は、LoRA のように一部だけ学習する場合に推奨される方式。
    gc_kwargs = {"use_reentrant": False}
    mode = cfg["training"]["kbit_prepare"]
    if mode == "peft":
        # PEFT の準備関数：量子化されていないパラメータ（埋め込み・出力層・正規化層）を fp32 に変える。
        # このモデルは語彙が約20万と大きく、埋め込みと出力層を fp32 にすると VRAM の使用量が大きく増える。
        # スモークテストでは VRAM 割り当てが 13.95GiB になり、12GB の GPU から溢れた。
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg["training"]["gradient_checkpointing"],
            gradient_checkpointing_kwargs=gc_kwargs,
        )
    elif mode == "manual":
        # fp32 への変換をせず（bf16 のまま）、必要なことだけを手で行う：
        # gradient checkpointing を有効にし、入力の埋め込みの出力に勾配を流す
        # （重みを凍結した層だけを通ると、checkpointing の区間に勾配が流れなくなるため）。
        if cfg["training"]["gradient_checkpointing"]:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
        model.enable_input_require_grads()
    else:
        raise ValueError(f"kbit_prepare が不明です: {mode}")
    lcfg = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["alpha"],
        lora_dropout=lcfg["dropout"],
        target_modules=lcfg["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    ))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"学習するパラメータ: {trainable:,}（全体 {total:,} の {100 * trainable / total:.3f}%）", flush=True)
    assert torch.cuda.is_bf16_supported(), "この GPU は bf16 に対応していません"
    return model, trainable


def build_args(cfg: dict, out_dir: Path, smoke: bool, eval_on_start: bool, trial_steps: int | None = None):
    from transformers import TrainingArguments

    t = cfg["training"]
    s = dict(cfg["smoke"]) if smoke else {}
    if trial_steps:
        # 短い試行：数ステップだけ学習し、評価と保存はしない（メモリと速度を見るだけ）。
        s["max_steps"] = trial_steps
        eval_on_start = False
    args = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=t["per_device_batch_size"],
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=t["gradient_accumulation_steps"],
        learning_rate=t["learning_rate"],
        lr_scheduler_type=t["lr_scheduler"],
        # 1 未満の値は、全ステップ数に対する割合として扱われる（transformers 5.x）。
        warmup_steps=t["warmup_ratio"],
        num_train_epochs=t["epochs"],
        max_steps=s.get("max_steps", -1),
        optim=t["optimizer"],
        max_grad_norm=t["max_grad_norm"],
        # bf16 で計算する（fp16 は使わない）。Ampere 以降の GPU は bf16 に対応していて、
        # fp16 と違って値の範囲が広く、損失のスケーリングなしでもオーバーフローしにくい。
        bf16=True,
        fp16=False,
        gradient_checkpointing=t["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_strategy="steps",
        logging_steps=t["logging_steps"],
        eval_strategy="no" if trial_steps else "steps",
        eval_steps=s.get("eval_steps", t["eval_steps"]),
        eval_on_start=eval_on_start,
        save_strategy="no" if trial_steps else "steps",
        save_steps=s.get("save_steps", t["save_steps"]),
        save_total_limit=t["save_total_limit"],
        # val loss（サブセット）が最良のチェックポイントを、最後に読み込み直して best/ に保存する。
        load_best_model_at_end=not trial_steps,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        # 評価では loss だけを計算する。ロジット（語彙 約20万 × 1024 トークン）を集めると
        # メモリを大量に使うため。
        prediction_loss_only=True,
        label_names=["labels"],
        remove_unused_columns=False,
        include_num_input_tokens_seen="non_padding",
        report_to=["tensorboard"],
        disable_tqdm=True,  # ログをファイルで tail -f しやすくするため、進捗バーを出さない
        seed=t["seed"],
        data_seed=t["seed"],
    )
    # 作業者の指示：bf16 を使い、fp16 は使わない。
    assert args.bf16 and not args.fp16
    return args


def prepare_run_dir(out_dir: Path, fresh: bool) -> None:
    if fresh and any(out_dir.glob("checkpoint-*")):
        raise SystemExit(f"{out_dir} にはすでにチェックポイントがあります。別の --run-name を使うか、"
                         "再開なら --resume-from を指定してください。")
    out_dir.mkdir(parents=True, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA 学習")
    parser.add_argument("--run-name", help="出力先 outputs/<run-name>")
    parser.add_argument("--smoke", action="store_true", help="スモークテストの設定（少ないステップ）で走らせる")
    parser.add_argument("--resume-from", help="このチェックポイントから再開する")
    parser.add_argument("--resume-check", metavar="RUN_DIR",
                        help="RUN_DIR の途中のチェックポイントから再開し、元の run と loss を比べる")
    parser.add_argument("--trial-steps", type=int,
                        help="この数のステップだけ学習し、メモリと速度を報告する（評価・保存なし）")
    a = parser.parse_args()

    import torch
    from transformers import Trainer

    from pastiche_lm.modeling import load_tokenizer

    cfg = load_config("train_qlora")
    data_cfg = load_config("data")["dataset"]
    t = cfg["training"]
    root = resolve_path(t["output_root"])

    if a.resume_check:
        orig = resolve_path(a.resume_check)
        out_dir = orig / "resume_check"
        resume = orig / f"checkpoint-{cfg['smoke']['resume_check_from']}"
        if not resume.exists():
            raise SystemExit(f"{resume} がありません。先にスモークテストを走らせてください。")
    elif a.run_name:
        out_dir = root / a.run_name
        resume = resolve_path(a.resume_from) if a.resume_from else None
    else:
        raise SystemExit("--run-name か --resume-check を指定してください。")
    fresh = resume is None
    prepare_run_dir(out_dir, fresh)
    # TensorBoard の出力先（transformers 5.x は環境変数で指定する）。
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(out_dir / "tb")

    print(f"出力先: {out_dir}  再開: {resume or 'なし'}  スモーク: {a.smoke}", flush=True)
    print(f"torch {torch.__version__} / GPU {torch.cuda.get_device_name(0)} / bf16 対応 {torch.cuda.is_bf16_supported()}",
          flush=True)

    tok = load_tokenizer(cfg["model"])
    max_len = t["max_seq_len"]
    data_dir = resolve_path(data_cfg["output_dir"])
    train_ds = load_split(data_dir / "train.jsonl", tok, max_len)
    val_ds = load_split(data_dir / "val.jsonl", tok, max_len)
    subset_idx = select_eval_subset(len(val_ds), t["eval_subset_size"])
    eval_ds = val_ds.select(subset_idx)
    print(f"train {len(train_ds)} チャンク / val {len(val_ds)} チャンク（学習中の評価は {len(eval_ds)} チャンク）",
          flush=True)

    # 再現と記録のため、設定・データの統計・評価に使うチャンクの番号を run と一緒に保存する（SPEC 6.4）。
    shutil.copy(CONFIG_DIR / "train_qlora.yaml", out_dir / "train_qlora.yaml")
    shutil.copy(data_dir / "stats.json", out_dir / "data_stats.json")
    (out_dir / "eval_subset.json").write_text(json.dumps(subset_idx), encoding="utf-8")

    model, trainable = build_model(cfg)
    print(f"読み込み直後: {memory_now()}", flush=True)
    args = build_args(cfg, out_dir, a.smoke, eval_on_start=fresh, trial_steps=a.trial_steps)
    print(f"精度: bf16={args.bf16} fp16={args.fp16}  オプティマイザ: {args.optim}  "
          f"gradient checkpointing: {args.gradient_checkpointing}  準備の方法: {t['kbit_prepare']}  "
          f"max_seq_len: {max_len}  PYTORCH_ALLOC_CONF: {os.environ.get('PYTORCH_ALLOC_CONF')}", flush=True)

    stats = StepStats()
    trainer = Trainer(
        model=model,
        args=args,
        data_collator=Collator(tok.pad_token_id),
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        callbacks=[make_callback(stats, t.get("abort_vram_gib"))],
    )
    t0 = time.time()
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    train_minutes = (time.time() - t0) / 60

    if a.trial_steps:
        report = {
            "準備の方法": t["kbit_prepare"],
            "PYTORCH_ALLOC_CONF": os.environ.get("PYTORCH_ALLOC_CONF"),
            "max_seq_len": max_len,
            "終えたステップ数": trainer.state.global_step,
            "各ステップの秒数": [round(s, 1) for s, _ in stats.steps],
            "各ステップのトークン数": [n for _, n in stats.steps],
            "速度": stats.summary(),
            "メモリ": memory_now(),
        }
        (out_dir / "trial.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return

    trainer.save_state()

    if a.resume_check:
        report = compare_resume(orig, out_dir, cfg)
        report["メモリ"] = memory_now()
        (out_dir / "resume_check.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return

    # 学習の最後に1回だけ、全 val で評価する（最良のチェックポイントを読み込み直した状態）。
    t1 = time.time()
    full = trainer.evaluate(eval_dataset=val_ds, metric_key_prefix="full_val")
    full_eval_s = time.time() - t1
    best_dir = out_dir / "best"
    trainer.save_model(str(best_dir))  # LoRA のアダプタだけが保存される

    hist = trainer.state.log_history
    evals = [(h["step"], h["eval_loss"]) for h in hist if "eval_loss" in h]
    losses = [h["loss"] for h in hist if "loss" in h]
    speed = stats.summary()
    n_train = len(train_ds)
    per_step = t["per_device_batch_size"] * t["gradient_accumulation_steps"]
    full_steps = math.ceil(n_train / per_step) * t["epochs"]
    adapter_mb = sum(f.stat().st_size for f in best_dir.glob("adapter_model*")) / 1024**2
    report = {
        "学習するパラメータ数": trainable,
        "評価（サブセット）: ステップ → eval_loss": {str(s): round(v, 4) for s, v in evals},
        "ベースモデルの val loss（ステップ0、サブセット）": round(evals[0][1], 4) if evals and evals[0][0] == 0 else None,
        "全 val の loss（最良のチェックポイント）": round(full["full_val_loss"], 4),
        "全 val の perplexity": round(math.exp(full["full_val_loss"]), 2),
        "最良のチェックポイント": trainer.state.best_model_checkpoint,
        "train loss（最初の5ステップの平均 → 最後の5ステップの平均）": [
            round(statistics.mean(losses[:5]), 4), round(statistics.mean(losses[-5:]), 4)] if losses else None,
        "速度": speed,
        "学習の所要時間（分、評価・保存を含む）": round(train_minutes, 1),
        "全 val 評価の秒数": round(full_eval_s, 1),
        "メモリ": memory_now(),
        "アダプタのサイズ MB": round(adapter_mb, 1),
        "本学習の見積もり": estimate_full_minutes(
            speed["1ステップの秒数（中央値、最初を除く）"], full_steps, t["eval_steps"],
            speed["評価1回の秒数（サブセット、中央値）"], full_eval_s, t["save_steps"],
            speed["保存1回の秒数（中央値）"]),
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def compare_resume(orig: Path, resumed: Path, cfg: dict) -> dict:
    """再開した run と元の run を、同じステップどうしで比べる。

    Trainer はチェックポイントに、オプティマイザ・学習率スケジューラ・乱数・データの順番の状態を
    保存している。正しく再開できていれば、再開後のステップの学習率は元の run と同じで、
    loss もほぼ同じになる（GPU の計算は完全には同じ順にならないので、少しの差は出る）。
    """
    a = json.loads((orig / "trainer_state.json").read_text(encoding="utf-8"))["log_history"]
    b = json.loads((resumed / "trainer_state.json").read_text(encoding="utf-8"))["log_history"]
    start = cfg["smoke"]["resume_check_from"]
    ta = {h["step"]: h for h in a if "loss" in h}
    tb = {h["step"]: h for h in b if "loss" in h and h["step"] > start}
    steps = sorted(set(ta) & set(tb))
    loss_diff = [abs(ta[s]["loss"] - tb[s]["loss"]) for s in steps]
    lr_diff = [abs(ta[s]["learning_rate"] - tb[s]["learning_rate"]) for s in steps]
    tol = cfg["smoke"]["resume_loss_tolerance"]
    first = min(tb) if tb else None
    return {
        "再開したチェックポイント": f"checkpoint-{start}",
        "再開後の最初のステップ": first,
        "比べたステップ": steps,
        "loss の差の最大": round(max(loss_diff), 5) if loss_diff else None,
        "学習率の差の最大": max(lr_diff) if lr_diff else None,
        "判定": bool(steps) and first == start + 1 and max(loss_diff) <= tol and max(lr_diff) < 1e-12,
    }


if __name__ == "__main__":
    main()
