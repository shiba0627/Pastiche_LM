"""ベースモデルとトークナイザの読み込み（学習・生成・評価で共通に使う）。"""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def build_bnb_config(quant_cfg: dict[str, Any]) -> BitsAndBytesConfig:
    """4bit 量子化の設定を作る。

    8B モデルを bf16 のまま載せると重みだけで約16GBになり、12GB の GPU に入らない。
    NF4（正規分布に合わせた4bit形式）で量子化すると約5GBに収まり、残りを学習に使える。
    double quantization は、量子化の係数そのものもさらに量子化して、少しだけ節約する。
    """
    return BitsAndBytesConfig(
        load_in_4bit=quant_cfg["load_in_4bit"],
        bnb_4bit_quant_type=quant_cfg["bnb_4bit_quant_type"],
        bnb_4bit_use_double_quant=quant_cfg["bnb_4bit_use_double_quant"],
        bnb_4bit_compute_dtype=getattr(torch, quant_cfg["bnb_4bit_compute_dtype"]),
    )


def load_tokenizer(model_cfg: dict[str, Any]):
    return AutoTokenizer.from_pretrained(
        model_cfg["name"],
        revision=model_cfg["revision"],
        trust_remote_code=model_cfg["trust_remote_code"],
    )


def load_for_inference(cfg: dict[str, Any], adapter: str | None = None):
    """生成・評価用に、トークナイザと 4bit のモデルを読み込む。adapter があれば LoRA を付ける。

    ベースとの比較は、同じモデルのまま base_mode() で LoRA を一時的に外して行う。
    モデルを2回読み込むより速く、VRAM も1つ分で済む。
    """
    tok = load_tokenizer(cfg["model"])
    model = load_quantized_model(cfg["model"], cfg["quantization"])
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


def base_mode(model):
    """with base_mode(model): の中では、LoRA を外したベースモデルとして動く。LoRA がなければ何もしない。"""
    from contextlib import nullcontext

    return model.disable_adapter() if hasattr(model, "disable_adapter") else nullcontext()


def load_quantized_model(model_cfg: dict[str, Any], quant_cfg: dict[str, Any]):
    """ベースモデルを 4bit で GPU に読み込む。

    low_cpu_mem_usage=True にすると、重みのファイルを1つずつ読みながら量子化して GPU に送る。
    一度に全部をメインメモリに展開しないので、WSL のメモリ（既定で PC の半分）でも足りやすい。
    """
    return AutoModelForCausalLM.from_pretrained(
        model_cfg["name"],
        revision=model_cfg["revision"],
        trust_remote_code=model_cfg["trust_remote_code"],
        quantization_config=build_bnb_config(quant_cfg),
        dtype=getattr(torch, quant_cfg["bnb_4bit_compute_dtype"]),
        device_map={"": 0},
        low_cpu_mem_usage=True,
        # None（未指定）だと transformers 5.x は Hub のカーネルを自動で使う。設定で明示的に決める。
        use_kernels=model_cfg["use_hub_kernels"],
    )
