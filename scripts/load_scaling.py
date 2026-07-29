"""
Phase 1: how does throughput and per-request latency change with batch size?

The scenario: N requests all arrive at once (t=0) and the server works
through them with a fixed batch size B. B=1 is naive sequential serving.

Two curves to watch:
  * throughput (tok/s) should RISE with B — decode is memory-bandwidth
    bound, so one pass over the weights serving 8 rows beats 8 passes.
  * per-request latency should also rise, because a request now waits for
    its whole batch. The gap between median and max is the tail, and it is
    the reason real engines use continuous batching instead of this.
"""
import argparse
import csv
import statistics

import torch

from engine import encode, load, run_batch

PROMPTS = [
    "Explain what a KV cache is in one paragraph.",
    "What is quantization in machine learning?",
    "How do transformers work?",
    "Write a haiku about GPUs.",
    "Why is decoding memory-bandwidth bound?",
    "What does TTFT stand for and why does it matter?",
    "Name three ways to reduce VRAM usage during inference.",
    "What is continuous batching?",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument("--out", default="results/load_scaling.csv")
    args = parser.parse_args()

    batch_sizes = [int(b) for b in args.batch_sizes.split(",")]

    print(f"Loading {args.model}...")
    model, tokenizer = load(args.model, args.dtype)
    encoded = encode(tokenizer, PROMPTS)
    n = len(encoded)

    rows = []
    for bs in batch_sizes:
        if bs > n:
            continue

        # All n requests are queued at t=0; we serve them bs at a time.
        # A request's latency is measured from that shared arrival moment,
        # so requests in later batches correctly pay for queueing delay.
        elapsed = 0.0
        latencies, ttfts, total_tokens = [], [], 0
        peak_mem = 0.0

        for start in range(0, n, bs):
            chunk = encoded[start : start + bs]
            res = run_batch(model, tokenizer, chunk, args.max_new_tokens)

            ttfts.append(elapsed + res.ttft)
            latencies.extend(elapsed + f for f in res.finish_times)
            total_tokens += sum(res.new_tokens)
            peak_mem = max(peak_mem, res.peak_mem_gb)
            elapsed += max(res.finish_times)

        wall = elapsed
        row = {
            "batch_size": bs,
            "requests": n,
            "wall_s": round(wall, 3),
            "throughput_tok_s": round(total_tokens / wall, 1),
            "ttft_first_batch_ms": round(ttfts[0] * 1000, 1),
            "lat_min_s": round(min(latencies), 3),
            "lat_median_s": round(statistics.median(latencies), 3),
            "lat_max_s": round(max(latencies), 3),
            "peak_mem_gb": round(peak_mem, 2),
        }
        rows.append(row)
        print(
            f"bs={bs:<2} wall={row['wall_s']:6.2f}s  "
            f"tput={row['throughput_tok_s']:7.1f} tok/s  "
            f"latency min/med/max = {row['lat_min_s']:.2f}/"
            f"{row['lat_median_s']:.2f}/{row['lat_max_s']:.2f}s  "
            f"peak={row['peak_mem_gb']:.2f}GB"
        )
        torch.cuda.empty_cache()

    import os

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    base = rows[0]
    print(f"\nWrote {args.out}")
    print("\n--- vs. sequential (bs=1) ---")
    for row in rows[1:]:
        print(
            f"bs={row['batch_size']:<2} "
            f"throughput {row['throughput_tok_s'] / base['throughput_tok_s']:.2f}x   "
            f"max latency {row['lat_max_s'] / base['lat_max_s']:.2f}x   "
            f"tail spread (max/median) {row['lat_max_s'] / row['lat_median_s']:.2f}x"
        )


if __name__ == "__main__":
    main()
