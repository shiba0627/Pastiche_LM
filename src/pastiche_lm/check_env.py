"""フェーズ0の動作確認：CUDA が使えるか、ベースモデルを 4bit で読み込んで1文生成できるか。

実行：uv run python -m pastiche_lm.check_env
"""

from __future__ import annotations

import resource
import time

import psutil
import torch

from pastiche_lm.config import load_config
from pastiche_lm.modeling import load_quantized_model, load_tokenizer

GIB = 1024**3


def report_memory(label: str) -> None:
    """GPU とメインメモリの使用量を表示する。

    12GB の GPU と WSL のメモリ上限の両方がボトルネックになり得るので、両方を見る。
    """
    rss = psutil.Process().memory_info().rss / GIB
    # 読み込み中に一瞬だけ増える分は、その時点の値では見えない。
    # WSL のメモリ上限に収まるかを判断するには、プロセス開始からのピークが必要。
    # Linux の ru_maxrss は KiB 単位。
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / GIB
    line = f"[{label}] RAM(このプロセス) {rss:.1f} GiB / ピーク {peak_rss:.1f} GiB"
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / GIB
        peak = torch.cuda.max_memory_allocated() / GIB
        line += f" | VRAM 使用中 {alloc:.2f} GiB / ピーク {peak:.2f} GiB"
    print(line, flush=True)


def main() -> None:
    cfg = load_config("train_qlora")

    print(f"torch {torch.__version__} / CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA が使えません。WSL で nvidia-smi が動くか確認してください。")
    print(f"GPU: {torch.cuda.get_device_name(0)} / bf16: {torch.cuda.is_bf16_supported()}")
    total = psutil.virtual_memory().total / GIB
    print(f"メインメモリ（WSL から見える量）: {total:.1f} GiB")

    t0 = time.time()
    tokenizer = load_tokenizer(cfg["model"])
    model = load_quantized_model(cfg["model"], cfg["quantization"])
    model.eval()
    print(f"モデル読み込み: {cfg['model']['name']}（{time.time() - t0:.0f} 秒）")
    report_memory("読み込み後")

    prompt = cfg["check_env"]["prompt"]
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=cfg["check_env"]["max_new_tokens"],
            do_sample=False,  # 動作確認なので、毎回同じ結果になる貪欲法で生成する
        )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    print("--- 入力 ---")
    print(prompt)
    print("--- 生成 ---")
    print(tokenizer.decode(new_tokens, skip_special_tokens=True))
    report_memory("生成後")


if __name__ == "__main__":
    main()
