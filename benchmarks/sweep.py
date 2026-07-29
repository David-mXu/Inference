"""
The one command: sweep models x batch sizes, reporting speed, memory AND
accuracy for every cell.

    uv run benchmarks/sweep.py --models qwen1.5b,qwen1.5b-awq --batch-sizes 1,2,4,8 \
        --workload gsm8k --n 100

Why accuracy belongs in a batch-size sweep at all: greedy decoding is
deterministic for a given sequence in exact arithmetic, but changing the
batch size changes GEMM shapes and floating-point reduction order, and
left-padding perturbs the numerics further. Those last-bit differences flip
near-tie argmaxes, and one flipped token early in a chain of reasoning
cascades into a different answer. So accuracy can genuinely drift across
batch sizes — that is the batch-invariance problem real engines fight, and
this sweep is set up to show it rather than assume it away.

Results append to results/runs.csv (tidy, one row per cell). Run
`uv run benchmarks/report.py` afterwards for the HTML writeup.
"""
import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

import torch

from interference import models, scheduler, workloads
from interference.engine import encode

# Worker processes emit result rows on stdout behind this marker; every other
# line is passed through so progress still streams live to the terminal.
ROW_MARKER = "@@ROW@@ "

# HF's httpx client logs every metadata request at INFO, which buries the
# actual results under hundreds of lines.
for _noisy in ("httpx", "httpcore", "urllib3", "filelock"):
    __import__("logging").getLogger(_noisy).setLevel(__import__("logging").WARNING)

FIELDS = [
    "run_id", "timestamp", "model", "repo", "quant", "batch_size", "policy",
    "workload", "n", "arrival_rate", "accuracy", "unparseable",
    "throughput_tok_s", "ttft_p50_ms", "lat_p50_s", "lat_p95_s", "lat_max_s",
    "wait_p95_s", "gpu_util", "peak_mem_gb", "weights_mem_gb", "max_new_tokens",
]


def pct(values, q):
    """Percentile by nearest-rank. With <20 samples p95 is basically max."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))
    return ordered[idx]


def kv_budget_tokens(model, frac):
    """
    How many KV tokens we let the scheduler commit to at once, derived from
    free VRAM rather than guessed. This is the knob that turns "too many
    requests" into a queue instead of an OOM.
    """
    free, _ = torch.cuda.mem_get_info()
    return max(1, int(free * frac / models.kv_bytes_per_token(model)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", default="qwen1.5b",
                   help="comma-separated registry names or HF repo ids")
    p.add_argument("--batch-sizes", default="1,2,4,8")
    p.add_argument("--workload", default="chat", choices=["chat", "gsm8k"])
    p.add_argument("--n", type=int, default=None, help="number of requests")
    p.add_argument("--repeat", type=int, default=1, help="tile the chat prompt set")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--arrival-rate", type=float, default=0.0,
                   help="requests/sec (Poisson). 0 = all arrive at once")
    p.add_argument("--kv-budget-frac", type=float, default=0.6,
                   help="fraction of free VRAM the KV cache may claim")
    p.add_argument("--policy", default="static", choices=["static", "continuous"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/runs.csv")
    p.add_argument("--list-models", action="store_true")
    p.add_argument("--in-process", action="store_true",
                   help="run all models in this process (no subprocess isolation)")
    p.add_argument("--worker-model", default=None, help=argparse.SUPPRESS)
    p.add_argument("--run-id", default=None, help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.list_models:
        for name, spec in models.REGISTRY.items():
            print(f"  {name:16} {spec.repo:38} {spec.quant}")
        return

    if args.worker_model:
        run_model(args.worker_model, args, emit_json=True)
        return

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    args.run_id = run_id
    model_names = [m.strip() for m in args.models.split(",")]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    new_file = not os.path.exists(args.out)
    out = open(args.out, "a", newline="")
    writer = csv.DictWriter(out, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()

    rows = []
    for name in model_names:
        if args.in_process:
            rows.extend(_persist(run_model(name, args), writer, out))
            continue
        # Each model gets its own process. Not just tidiness: gptqmodel's AWQ
        # kernels leave their weights allocated even after the last Python
        # reference is dropped, so an in-process sweep would stack models in
        # VRAM and OOM on 8GB. Process exit is the only reliable free.
        rows.extend(_persist(_run_worker(name, args), writer, out))

    out.close()
    if not rows:
        print("\nNo cells completed.")
        return

    with open(f"results/{run_id}.json", "w") as f:
        json.dump({"args": {k: v for k, v in vars(args).items()
                            if k not in ("worker_model",)}, "rows": rows}, f, indent=2)

    print(f"\nWrote {len(rows)} rows to {args.out} (run_id {run_id})")
    print("Run `uv run benchmarks/report.py` to build the HTML report.")


def _persist(rows, writer, out):
    for row in rows:
        writer.writerow(row)
    out.flush()  # a crash mid-sweep must not lose completed cells
    return rows


def _run_worker(name, args):
    """Run one model in a child process, streaming its output, collecting rows."""
    argv = [
        sys.executable, os.path.abspath(__file__),
        "--worker-model", name,
        "--models", name,
        "--batch-sizes", args.batch_sizes,
        "--workload", args.workload,
        "--max-new-tokens", str(args.max_new_tokens),
        "--arrival-rate", str(args.arrival_rate),
        "--kv-budget-frac", str(args.kv_budget_frac),
        "--policy", args.policy,
        "--seed", str(args.seed),
        "--repeat", str(args.repeat),
        "--run-id", args.run_id,
    ]
    if args.n is not None:
        argv += ["--n", str(args.n)]

    # No cwd juggling needed: `interference` is an installed package, so the
    # child resolves its imports the same way from anywhere.
    rows = []
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=None,
                            text=True, bufsize=1)
    for line in proc.stdout:
        if line.startswith(ROW_MARKER):
            rows.append(json.loads(line[len(ROW_MARKER):]))
        else:
            print(line, end="")
    proc.wait()
    if proc.returncode != 0 and not rows:
        print(f"  worker for {name} exited {proc.returncode}")
    return rows


def run_model(name, args, emit_json=False):
    """Sweep every batch size for a single model. Returns the result rows."""
    policy = {"static": scheduler.StaticBatching,
              "continuous": scheduler.ContinuousBatching}[args.policy]()
    batch_sizes = [int(b) for b in args.batch_sizes.split(",")]

    workload = workloads.build(args.workload, n=args.n, repeat=args.repeat)
    arrivals = scheduler.make_arrivals(len(workload.prompts), args.arrival_rate, args.seed)

    spec = models.resolve(name)
    print(f"\n=== {name}  ({spec.repo}, quant={spec.quant}) ===")
    print(f"  {len(workload.prompts)} requests, "
          f"{'burst' if args.arrival_rate <= 0 else f'{args.arrival_rate} req/s'}, "
          f"{'graded' if workload.graded else 'speed only'}")
    try:
        model, tokenizer, weights_gb = models.load(spec)
    except Exception as exc:  # keep sweeping the other models
        print(f"  FAILED to load: {type(exc).__name__}: {exc}")
        return []

    print(f"  weights {weights_gb:.2f} GB, "
          f"KV {models.kv_bytes_per_token(model) / 1024:.1f} KB/token")
    encoded = encode(tokenizer, workload.prompts)
    budget = kv_budget_tokens(model, args.kv_budget_frac)
    print(f"  KV budget {budget} tokens ({args.kv_budget_frac:.0%} of free VRAM)")

    rows = []
    for bs in batch_sizes:
        reqs = [
            scheduler.Request(
                id=i, prompt=workload.prompts[i], input_ids=encoded[i],
                arrival_t=arrivals[i],
                gold=workload.golds[i] if workload.graded else None,
            )
            for i in range(len(encoded))
        ]
        t0 = time.perf_counter()
        stats = scheduler.run(
            model, tokenizer, reqs, policy,
            max_batch_size=bs, kv_budget_tokens=budget,
            max_new_tokens=args.max_new_tokens,
        )
        wall = time.perf_counter() - t0

        accuracy = unparseable = None
        if workload.graded:
            correct, unparseable = workloads.grade(
                [r.text for r in stats.requests], workload.golds
            )
            accuracy = correct / len(stats.requests)

        lat = [r.latency for r in stats.requests]
        row = {
            "run_id": args.run_id,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model": name, "repo": spec.repo, "quant": spec.quant,
            "batch_size": bs, "policy": policy.name,
            "workload": workload.name, "n": len(stats.requests),
            "arrival_rate": args.arrival_rate,
            "accuracy": round(accuracy, 4) if accuracy is not None else "",
            "unparseable": unparseable if unparseable is not None else "",
            "throughput_tok_s": round(stats.throughput, 1),
            "ttft_p50_ms": round(statistics.median(r.ttft for r in stats.requests) * 1000, 1),
            "lat_p50_s": round(pct(lat, 0.50), 3),
            "lat_p95_s": round(pct(lat, 0.95), 3),
            "lat_max_s": round(max(lat), 3),
            "wait_p95_s": round(pct([r.wait_t for r in stats.requests], 0.95), 3),
            "gpu_util": round(stats.gpu_utilization, 3),
            "peak_mem_gb": round(stats.peak_mem_gb, 2),
            "weights_mem_gb": round(weights_gb, 2),
            "max_new_tokens": args.max_new_tokens,
        }
        rows.append(row)

        acc_str = f"  acc={accuracy:.1%}" if accuracy is not None else ""
        print(f"  bs={bs:<3} {row['throughput_tok_s']:7.1f} tok/s  "
              f"lat p50/p95/max = {row['lat_p50_s']:.2f}/{row['lat_p95_s']:.2f}/"
              f"{row['lat_max_s']:.2f}s  peak={row['peak_mem_gb']:.2f}GB"
              f"{acc_str}  ({wall:.0f}s)")
        if emit_json:
            # Stream each cell up to the parent as it completes.
            print(ROW_MARKER + json.dumps(row), flush=True)

    del model, tokenizer, encoded, reqs, stats
    models.unload()
    return rows


if __name__ == "__main__":
    main()
