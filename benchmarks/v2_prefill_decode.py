"""P1: time one prefill step and one decode step of the engine-v2 model (your Qwen3-0.6B).

Write your predictions in results/PREDICTIONS.md BEFORE you run this.

    uv run benchmarks/v2_prefill_decode.py                  # both sweeps
    uv run benchmarks/v2_prefill_decode.py --sweep length   # prompt length at batch 1
    uv run benchmarks/v2_prefill_decode.py --sweep batch    # batch size at a fixed prompt length

Each run prints a table and appends rows to results/v2_prefill_decode.csv.

How time is measured (this goes in CLAIMS.md with any number you keep):
- wall clock (time.perf_counter) with torch.cuda.synchronize() before and after each forward,
  so the time covers everything one step costs: Python, kernel launches and GPU work.
- prompt tokens are random ids. The work a forward does depends on shapes, not token values.
- prefill time is the median over --repeats runs; decode time is the median over --decode-steps steps.
- dtype is whatever --dtype says (fp32 by default, matching tests/v2). TF32 stays off.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

from inference.v2.kv_cache import KVCache
from inference.v2.loader import load_qwen3

RESULTS = Path(__file__).resolve().parent.parent / "results" / "v2_prefill_decode.csv"


def sync_time(fn):
    """Run fn() and return (result, wall milliseconds), with the GPU drained on both sides."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1000


@torch.inference_mode()
def measure(model, cfg, batch: int, prompt_len: int, decode_steps: int, repeats: int) -> dict:
    prefill_ms = []
    for _ in range(repeats):
        caches = [KVCache() for _ in range(cfg.num_hidden_layers)]
        ids = torch.randint(0, cfg.vocab_size, (batch, prompt_len), device="cuda")
        torch.cuda.reset_peak_memory_stats()
        logits, ms = sync_time(lambda: model(ids, kv_caches=caches))
        prefill_ms.append(ms)

    # Decode continues from the last repeat's cache.
    step_ms = []
    tok = logits[:, -1].argmax(-1, keepdim=True)
    for _ in range(decode_steps):
        logits, ms = sync_time(lambda: model(tok, kv_caches=caches))
        step_ms.append(ms)
        tok = logits[:, -1].argmax(-1, keepdim=True)

    p = statistics.median(prefill_ms)
    d = statistics.median(step_ms)
    return {
        "batch": batch,
        "prompt_len": prompt_len,
        "decode_steps": decode_steps,
        "prefill_ms": round(p, 3),
        "prefill_tok_s": round(batch * prompt_len / p * 1000, 1),
        "decode_ms_median": round(d, 3),
        "decode_ms_first": round(step_ms[0], 3),
        "decode_ms_last": round(step_ms[-1], 3),
        "decode_tok_s": round(batch / d * 1000, 1),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", choices=["length", "batch", "both"], default="both")
    ap.add_argument("--lengths", default="32,64,128,256,512,1024,2048", help="prompt lengths for the length sweep (batch 1)")
    ap.add_argument("--batches", default="1,2,4,8,16", help="batch sizes for the batch sweep")
    ap.add_argument("--batch-prompt-len", type=int, default=128, help="prompt length used in the batch sweep")
    ap.add_argument("--decode-steps", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32")
    ap.add_argument("--out", type=Path, default=RESULTS)
    args = ap.parse_args()

    dtype = getattr(torch, args.dtype)
    model, cfg = load_qwen3(device="cuda", dtype=dtype)
    gpu = torch.cuda.get_device_name()
    print(f"{gpu} | {args.dtype} | weights {torch.cuda.memory_allocated() / 1e9:.2f} GB")

    # Warm-up: first calls pay for CUDA context setup and kernel selection.
    measure(model, cfg, batch=1, prompt_len=16, decode_steps=2, repeats=1)

    plan = []
    if args.sweep in ("length", "both"):
        plan += [("length", 1, int(n)) for n in args.lengths.split(",")]
    if args.sweep in ("batch", "both"):
        plan += [("batch", int(b), args.batch_prompt_len) for b in args.batches.split(",")]

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for sweep, batch, prompt_len in plan:
        try:
            r = measure(model, cfg, batch, prompt_len, args.decode_steps, args.repeats)
        except torch.cuda.OutOfMemoryError:
            print(f"OOM at batch={batch} prompt_len={prompt_len}; skipping")
            torch.cuda.empty_cache()
            continue
        rows.append({"timestamp": stamp, "gpu": gpu, "dtype": args.dtype, "sweep": sweep, **r})
        torch.cuda.empty_cache()

    cols = ["sweep", "batch", "prompt_len", "prefill_ms", "prefill_tok_s",
            "decode_ms_median", "decode_ms_first", "decode_ms_last", "decode_tok_s", "peak_mem_gb"]
    print("  ".join(f"{c:>16}" for c in cols))
    for r in rows:
        print("  ".join(f"{r[c]!s:>16}" for c in cols))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    new = not args.out.exists()
    with args.out.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"appended {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
