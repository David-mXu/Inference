"""
Model registry: swap checkpoints and quantization formats by short name.

Two independent quantization axes are available, and they answer different
questions:

  * AWQ  (`-awq`)  — a pre-quantized repo someone else calibrated. This is
    what serving engines actually deploy, but the weights are not literally
    your FP16 weights, so an accuracy delta mixes format with calibration.
  * bitsandbytes (`-nf4`, `-int8`) — quantizes the *identical* checkpoint at
    load time. Slower kernels, but quantization is the only variable, which
    makes it the cleaner controlled experiment.

Measuring both is the point.
"""
import gc
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


@dataclass(frozen=True)
class ModelSpec:
    repo: str
    quant: str = "none"  # none | awq | nf4 | int8
    dtype: str = "float16"
    label: str = ""

    def __post_init__(self):
        if not self.label:
            object.__setattr__(self, "label", f"{self.repo.split('/')[-1]} [{self.quant}]")


_QWEN15 = "Qwen/Qwen2.5-1.5B-Instruct"
_QWEN3B = "Qwen/Qwen2.5-3B-Instruct"

REGISTRY = {
    # --- baseline, and the same weights quantized two different ways ---
    "qwen1.5b": ModelSpec(_QWEN15),
    "qwen1.5b-awq": ModelSpec(f"{_QWEN15}-AWQ", quant="awq"),
    "qwen1.5b-nf4": ModelSpec(_QWEN15, quant="nf4"),
    "qwen1.5b-int8": ModelSpec(_QWEN15, quant="int8"),
    # --- middle size point ---
    "qwen3b": ModelSpec(_QWEN3B),
    "qwen3b-awq": ModelSpec(f"{_QWEN3B}-AWQ", quant="awq"),
    "qwen3b-nf4": ModelSpec(_QWEN3B, quant="nf4"),
    # --- the run where 8GB actually bites ---
    "qwen8b-awq": ModelSpec("Qwen/Qwen3-8B-AWQ", quant="awq"),
}



def resolve(name):
    """Short registry name, or a raw HF repo id (quant inferred from the id)."""
    if name in REGISTRY:
        return REGISTRY[name]
    quant = "awq" if "awq" in name.lower() else "none"
    return ModelSpec(repo=name, quant=quant)


def load(spec):
    """
    Returns (model, tokenizer, weights_gb).

    weights_gb is a *delta* across the load, not an absolute reading, so a
    previous model's leftovers can never be attributed to this model. See
    unload() for why that matters.
    """
    baseline = torch.cuda.memory_allocated()
    kwargs = {"device_map": "cuda"}

    if spec.quant in ("nf4", "int8"):
        # Quantizes the FP16 checkpoint on the fly. compute_dtype stays fp16:
        # weights are stored 4/8-bit but matmuls still run in fp16.
        kwargs["quantization_config"] = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            if spec.quant == "nf4"
            else BitsAndBytesConfig(load_in_8bit=True)
        )
    elif spec.quant == "awq":
        # transformers' AWQ path rejects bfloat16 on CUDA and warns on
        # anything that is not fp16 (quantizer_awq.py), so pin it.
        kwargs["dtype"] = torch.float16
    else:
        kwargs["dtype"] = getattr(torch, spec.dtype)

    tokenizer = AutoTokenizer.from_pretrained(spec.repo)
    model = AutoModelForCausalLM.from_pretrained(spec.repo, **kwargs)
    model.eval()

    # The first CUDA call JIT-compiles Triton kernels (seconds). Burn it here
    # so it can never land inside a timed region downstream.
    with torch.no_grad():
        model(torch.zeros((1, 1), dtype=torch.long, device="cuda"), use_cache=False)
    torch.cuda.synchronize()

    return model, tokenizer, (torch.cuda.memory_allocated() - baseline) / 1e9


def unload():
    """
    Best-effort in-process free. The CALLER must drop its own references
    first (`del model, tokenizer`) — deleting a parameter inside this
    function would only clear the local name while the caller's reference
    keeps the weights alive.

    This is NOT reliable for every backend. Measured on this box: an FP16
    model frees completely (3.10 -> 0.01 GB), but an AWQ model loaded through
    gptqmodel's Marlin kernels leaves its full 1.16 GB allocated even after
    the last Python reference is gone — something in the kernel layer retains
    it. That is why sweep.py runs each model in its own subprocess and treats
    this function as a courtesy rather than a guarantee: process exit is the
    only thing that reliably returns VRAM to the OS.
    """
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated() / 1e9


def kv_bytes_per_token(model):
    """
    Bytes of KV cache one token costs for one sequence:

        2 (K and V) * layers * kv_heads * head_dim * dtype_bytes

    Note kv_heads, not attention heads — Qwen uses grouped-query attention,
    so several query heads share one KV head and the cache is far smaller
    than the naive formula suggests. This is what admission control budgets.
    """
    cfg = model.config
    kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    # KV cache is held in the compute dtype even when weights are 4-bit.
    dtype_bytes = 2
    return 2 * cfg.num_hidden_layers * kv_heads * head_dim * dtype_bytes
