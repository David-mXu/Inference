# Interference

Measuring LLM inference trade-offs on a single 8GB laptop GPU (RTX 4070 Laptop, WSL2).

Everything is hand-rolled rather than wrapped around `model.generate()` — the prefill/decode
split, KV cache growth, batch formation and admission control are all written out, because
those are exactly the things a serving engine manages and hides.

## Quick start

```bash
uv sync    # once — installs deps and the `interference` package itself

# one command: sweep models x batch sizes, report speed + memory + accuracy
uv run benchmarks/sweep.py --models qwen1.5b --batch-sizes 1,2,4,8 --workload chat

# graded, comparing quantization formats
uv run benchmarks/sweep.py --models qwen1.5b,qwen1.5b-awq,qwen1.5b-nf4 \
    --batch-sizes 1,4 --workload gsm8k --n 100

# staggered arrivals instead of a burst — this is where queueing shows up
uv run benchmarks/sweep.py --models qwen1.5b --batch-sizes 1,8 --arrival-rate 2

uv run benchmarks/sweep.py --list-models   # what's in the registry
uv run benchmarks/report.py                # results/runs.csv -> results/report.html
```

## Layout

Split by role, not by learning phase: comparing a serving engine against this
baseline has to reuse the same workloads, grading and report generator, so the
library/entry-point boundary is the one that actually matters.

`interference/` — the reusable library:

| File | What it does |
|---|---|
| `engine.py` | Batched prefill + decode loop, left-padding, per-request finish times. |
| `models.py` | Registry: short name -> checkpoint + quantization. Load/unload with VRAM accounting. |
| `workloads.py` | Prompt sets, GSM8K loading, answer grading. |
| `scheduler.py` | Request queue, arrival simulation, KV-budget admission control, batching policies. |
| `report.py` | Chart + HTML generation from results. |

`benchmarks/` — things you run:

| File | What it does |
|---|---|
| `prefill_decode.py` | Standalone single-batch script. Read this first — the whole prefill/decode idea in one file. |
| `sweep.py` | The main entry point. Runs the matrix, appends to `results/runs.csv`. |
| `report.py` | CLI for the report builder. |

## Quantization

Two independent axes, answering different questions:

- **AWQ** (`qwen1.5b-awq`, `qwen8b-awq`) — pre-quantized repos, what engines actually deploy.
  Backend is `gptqmodel`; the archived `autoawq` package is not used and `import awq` failing
  is expected. Must load in float16.
- **bitsandbytes** (`qwen1.5b-nf4`, `-int8`) — quantizes the *identical* FP16 checkpoint at
  load time, so quantization is the only variable. Slower kernels, cleaner experiment.

## Notes on the numbers

- Latency is measured from each request's **own arrival**, so it includes queueing delay.
  Under burst arrivals with small batches that delay dominates — that's head-of-line blocking.
- Accuracy is reported per batch size on purpose. Greedy decoding is deterministic in exact
  arithmetic, so those lines should be flat; any slope is floating-point (batch size changes
  GEMM shapes and reduction order, left-padding shifts numerics, near-tie argmaxes flip).
  That's the batch-invariance problem, visible on a laptop.
- `peak_mem_gb` is weights + KV cache + activations; `weights_mem_gb` isolates weights.

## Not done yet

`ContinuousBatching` in `interference/scheduler.py` is a documented stub. Static batching holds
every row until the slowest finishes; continuous batching evicts finished rows mid-decode and
admits queued requests into the freed slots. Implementing it against the existing
`BatchPolicy` interface is the next milestone.
