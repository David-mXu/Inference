"""P2: torch.profiler trace of the engine-v2 model (Qwen3-0.6B).

Answers the questions in results/PREDICTIONS.md:
- Top ops by GPU time in prefill (prompt 512)
- Top ops by GPU time in decode (batch 1, prompt 512)
- In decode, is the GPU busy or waiting on Python / CPU?

Exports Chrome trace files to results/ for viewing in chrome://tracing or ui.perfetto.dev.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from inference.v2.kv_cache import KVCache
from inference.v2.loader import load_qwen3

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def run_prefill_profile(model, cfg, prompt_len: int = 512) -> None:
    print(f"\n{'='*70}\n[P2] Profiling PREFILL (Prompt {prompt_len}, Batch 1)\n{'='*70}")
    caches = [KVCache() for _ in range(cfg.num_hidden_layers)]
    ids = torch.randint(0, cfg.vocab_size, (1, prompt_len), device="cuda")

    # Warmup
    model(ids, kv_caches=caches)
    torch.cuda.synchronize()

    # Profile
    fresh_caches = [KVCache() for _ in range(cfg.num_hidden_layers)]
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        with record_function("prefill_forward"):
            model(ids, kv_caches=fresh_caches)
            torch.cuda.synchronize()

    trace_file = RESULTS_DIR / "v2_profile_prefill.json"
    prof.export_chrome_trace(str(trace_file))
    print(f"Exported trace to {trace_file}")
    print("\nTop 10 ops by CUDA time total (Prefill):")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))


def run_decode_profile(model, cfg, prompt_len: int = 512, decode_steps: int = 4) -> None:
    print(f"\n{'='*70}\n[P2] Profiling DECODE (Batch 1, Prompt {prompt_len}, {decode_steps} Steps)\n{'='*70}")
    caches = [KVCache() for _ in range(cfg.num_hidden_layers)]
    ids = torch.randint(0, cfg.vocab_size, (1, prompt_len), device="cuda")
    logits = model(ids, kv_caches=caches)
    torch.cuda.synchronize()

    tok = logits[:, -1].argmax(-1, keepdim=True)

    # Warmup 1 decode step
    logits = model(tok, kv_caches=caches)
    torch.cuda.synchronize()

    # Profile subsequent decode steps
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
    ) as prof:
        with record_function("decode_forward_steps"):
            for _ in range(decode_steps):
                tok = logits[:, -1].argmax(-1, keepdim=True)
                logits = model(tok, kv_caches=caches)
            torch.cuda.synchronize()

    trace_file = RESULTS_DIR / "v2_profile_decode.json"
    prof.export_chrome_trace(str(trace_file))
    print(f"Exported trace to {trace_file}")
    print("\nTop 10 ops by CUDA time total (Decode):")
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prompt-len", type=int, default=512)
    ap.add_argument("--decode-steps", type=int, default=4)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    model, cfg = load_qwen3(device="cuda", dtype=dtype)
    print(f"Model loaded on {torch.cuda.get_device_name()} ({args.dtype})")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    run_prefill_profile(model, cfg, prompt_len=args.prompt_len)
    run_decode_profile(model, cfg, prompt_len=args.prompt_len, decode_steps=args.decode_steps)


if __name__ == "__main__":
    main()
