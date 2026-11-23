"""P4 / Checkpoint 2 Benchmark: Static Batching vs. Continuous Batching.

Measures the head-of-line blocking delta on your custom engine (v2 Qwen3-0.6B).
Simulates Poisson arrivals against measured GPU forward-pass durations:
- Static Batching: Runs batches up to max_batch_size to completion; short sequences
  are pinned until the longest finishes.
- Continuous Batching: Evicts sequences immediately upon completion and admits
  waiting requests into freed slots on the very next step.

Prints one comparison table with P50, P95, and P99 latency.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from inference.v2.kv_cache import KVCache
from inference.v2.loader import load_qwen3
from inference.v2.scheduler import ContinuousScheduler, SequenceStatus

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_FILE = RESULTS_DIR / "v2_batch_comparison.csv"


def sync_time(fn):
    """Run fn() and return (result, duration_seconds), GPU synchronized."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def pct(values: list[float], q: float) -> float:
    """Percentile by nearest-rank."""
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round(q * (len(s) - 1))))
    return s[idx]


@dataclass
class BenchmarkRequest:
    req_id: int
    prompt: str
    input_ids: torch.Tensor
    max_new_tokens: int
    arrival_t: float

    # Output metrics
    wait_t: float = 0.0
    ttft: float = 0.0
    latency: float = 0.0
    generated_tokens: int = 0


def make_workload(tokenizer, n: int = 16, arrival_rate: float = 2.0, seed: int = 42) -> list[BenchmarkRequest]:
    prompts = [
        "Explain what a KV cache is in one paragraph.",
        "Write a haiku about GPUs.",
        "What is quantization in machine learning?",
        "Why is decoding memory-bandwidth bound?",
        "Name three ways to reduce VRAM usage.",
        "What does TTFT stand for and why does it matter?",
        "What is continuous batching in serving?",
        "How do transformers handle positional encoding?",
    ]
    # Vary max_new_tokens so some requests finish very early (5-8 tokens)
    # and some run longer (20-30 tokens) to trigger head-of-line blocking.
    token_budgets = [6, 24, 8, 30, 5, 20, 8, 28]

    rng = random.Random(seed)
    requests = []
    t = 0.0

    for i in range(n):
        idx = i % len(prompts)
        p = prompts[idx]
        budget = token_budgets[idx]
        ids = tokenizer.encode(p, return_tensors="pt").to("cuda")

        requests.append(
            BenchmarkRequest(
                req_id=i,
                prompt=p,
                input_ids=ids,
                max_new_tokens=budget,
                arrival_t=t,
            )
        )
        if arrival_rate > 0:
            t += rng.expovariate(arrival_rate)

    return requests


# ---------------------------------------------------------------------------
# Static Batching Runner
# ---------------------------------------------------------------------------
def run_static_batching(model, requests: list[BenchmarkRequest], max_batch_size: int = 4, eos_token_id: int = 151643) -> dict:
    reqs = [
        BenchmarkRequest(
            req_id=r.req_id,
            prompt=r.prompt,
            input_ids=r.input_ids.clone(),
            max_new_tokens=r.max_new_tokens,
            arrival_t=r.arrival_t,
        )
        for r in requests
    ]
    unarrived = sorted(reqs, key=lambda r: r.arrival_t)
    queue: list[BenchmarkRequest] = []
    clock = 0.0
    total_tokens = 0
    num_layers = len(model.model.layers)

    while unarrived or queue:
        while unarrived and unarrived[0].arrival_t <= clock:
            queue.append(unarrived.pop(0))

        if not queue:
            clock = unarrived[0].arrival_t
            continue

        # Form static batch up to max_batch_size
        batch = queue[:max_batch_size]
        queue = queue[max_batch_size:]
        batch_start = clock

        # Prefill each sequence in the static batch
        caches = {r.req_id: [KVCache() for _ in range(num_layers)] for r in batch}
        last_tokens = {}
        tokens_generated = {r.req_id: 0 for r in batch}
        finished = {r.req_id: False for r in batch}

        for r in batch:
            logits, dt = sync_time(lambda: model(r.input_ids, kv_caches=caches[r.req_id]))
            clock += dt
            r.wait_t = batch_start - r.arrival_t
            r.ttft = clock - r.arrival_t

            tok = logits[:, -1, :].argmax(-1, keepdim=True)
            last_tokens[r.req_id] = tok
            tokens_generated[r.req_id] += 1
            if tok.item() == eos_token_id or tokens_generated[r.req_id] >= r.max_new_tokens:
                finished[r.req_id] = True

        # Static decode loop: runs until ALL sequences in the batch finish.
        # In static batching, the entire batch of slots is held and executed on every step
        # (finished rows cannot be freed or evicted without dynamic cache slicing).
        while not all(finished.values()):
            for r in batch:
                if not finished[r.req_id]:
                    logits, dt = sync_time(lambda: model(last_tokens[r.req_id], kv_caches=caches[r.req_id]))
                    clock += dt
                    tok = logits[:, -1, :].argmax(-1, keepdim=True)
                    last_tokens[r.req_id] = tok
                    tokens_generated[r.req_id] += 1
                    if tok.item() == eos_token_id or tokens_generated[r.req_id] >= r.max_new_tokens:
                        finished[r.req_id] = True
                else:
                    # Head-of-line waste: finished row still occupies the GPU slot
                    # and pays the execution cost until the slowest row finishes.
                    dummy_tok = last_tokens[r.req_id]
                    _, dt = sync_time(lambda: model(dummy_tok, kv_caches=caches[r.req_id]))
                    clock += dt

        # In static batching, everyone in the batch finishes when the batch finishes!
        for r in batch:
            r.latency = clock - r.arrival_t
            r.generated_tokens = tokens_generated[r.req_id]
            total_tokens += r.generated_tokens

    latencies = [r.latency for r in reqs]
    ttfts = [r.ttft for r in reqs]
    return {
        "policy": "Static Batching",
        "makespan_s": round(clock, 3),
        "total_tokens": total_tokens,
        "throughput_tok_s": round(total_tokens / clock if clock else 0.0, 1),
        "p50_latency_s": round(pct(latencies, 0.50), 3),
        "p95_latency_s": round(pct(latencies, 0.95), 3),
        "p99_latency_s": round(pct(latencies, 0.99), 3),
        "avg_ttft_s": round(sum(ttfts) / len(ttfts), 3),
    }


# ---------------------------------------------------------------------------
# Continuous Batching Runner
# ---------------------------------------------------------------------------
def run_continuous_batching(model, requests: list[BenchmarkRequest], max_batch_size: int = 4, eos_token_id: int = 151643) -> dict:
    reqs = [
        BenchmarkRequest(
            req_id=r.req_id,
            prompt=r.prompt,
            input_ids=r.input_ids.clone(),
            max_new_tokens=r.max_new_tokens,
            arrival_t=r.arrival_t,
        )
        for r in requests
    ]
    unarrived = sorted(reqs, key=lambda r: r.arrival_t)
    scheduler = ContinuousScheduler(model, max_batch_size=max_batch_size, eos_token_id=eos_token_id)
    clock = 0.0
    total_tokens = 0
    seq_map = {}

    while unarrived or not scheduler.is_finished():
        # Admit unarrived requests into scheduler's waiting queue if clock reached
        while unarrived and unarrived[0].arrival_t <= clock:
            r = unarrived.pop(0)
            seq = scheduler.add_request(r.req_id, r.input_ids, r.max_new_tokens, r.arrival_t)
            seq_map[seq.req_id] = (r, seq)

        if not scheduler.running and not scheduler.waiting:
            if unarrived:
                clock = unarrived[0].arrival_t
                continue
            else:
                break

        # Execute 1 step of continuous batching
        t0 = time.perf_counter()
        torch.cuda.synchronize()
        finished_this_step = scheduler.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        clock += dt

        # Record finish time for evicted requests
        for fseq in finished_this_step:
            r, _ = seq_map[fseq.req_id]
            r.latency = clock - r.arrival_t
            r.generated_tokens = fseq.num_generated
            r.ttft = (clock - r.arrival_t) - (dt * max(1, fseq.num_generated - 1))
            total_tokens += r.generated_tokens

    latencies = [r.latency for r in reqs]
    ttfts = [r.ttft for r in reqs]
    return {
        "policy": "Continuous Batching",
        "makespan_s": round(clock, 3),
        "total_tokens": total_tokens,
        "throughput_tok_s": round(total_tokens / clock if clock else 0.0, 1),
        "p50_latency_s": round(pct(latencies, 0.50), 3),
        "p95_latency_s": round(pct(latencies, 0.95), 3),
        "p99_latency_s": round(pct(latencies, 0.99), 3),
        "avg_ttft_s": round(sum(ttfts) / len(ttfts), 3),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=16, help="number of requests")
    ap.add_argument("--batch-size", type=int, default=4, help="max batch size")
    ap.add_argument("--arrival-rate", type=float, default=0.5, help="Poisson arrival rate (req/s)")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from inference.v2.config import DEFAULT_MODEL_ID

    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID)
    model, cfg = load_qwen3(device="cuda", dtype=torch.float32)
    gpu = torch.cuda.get_device_name()

    print(f"\n{'='*75}\nBenchmark: Static vs. Continuous Batching\nGPU: {gpu} | dtype: float32 | Requests: {args.n} | Max Batch Size: {args.batch_size}\n{'='*75}")

    workload = make_workload(tokenizer, n=args.n, arrival_rate=args.arrival_rate)

    print("\nRunning Static Batching...")
    static_res = run_static_batching(model, workload, max_batch_size=args.batch_size, eos_token_id=tokenizer.eos_token_id)

    print("Running Continuous Batching...")
    cont_res = run_continuous_batching(model, workload, max_batch_size=args.batch_size, eos_token_id=tokenizer.eos_token_id)

    rows = [static_res, cont_res]
    cols = ["policy", "throughput_tok_s", "p50_latency_s", "p95_latency_s", "p99_latency_s", "makespan_s"]

    print("\n" + "=" * 80)
    print("  ".join(f"{c:>18}" for c in cols))
    print("-" * 80)
    for r in rows:
        print("  ".join(f"{r[c]!s:>18}" for c in cols))
    print("=" * 80)

    # Calculate delta
    p50_drop = ((static_res["p50_latency_s"] - cont_res["p50_latency_s"]) / static_res["p50_latency_s"]) * 100
    p99_drop = ((static_res["p99_latency_s"] - cont_res["p99_latency_s"]) / static_res["p99_latency_s"]) * 100
    print(f"\n[Delta] P50 Latency Drop: {p50_drop:.1f}% | P99 Tail Latency Drop: {p99_drop:.1f}%")

    # Append to CSV
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    new = not RESULTS_FILE.exists()
    with open(RESULTS_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            writer.writeheader()
        writer.writerows(rows)
    print(f"Results appended to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
