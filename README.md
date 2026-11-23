# Inference

Measuring LLM inference trade-offs on a single 8GB laptop GPU (RTX 4070 Laptop, WSL2).

Everything is hand-rolled rather than wrapped around `model.generate()` — the prefill/decode
split, KV cache growth, batch formation and admission control are all written out, because
those are exactly the things a serving engine manages and hides.

## Quick start

```bash
uv sync    # once — installs deps and the `inference` package itself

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

`inference/` — the reusable library:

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

## Engine v2 (Custom Serving Engine — Completed & Frozen)

Engine v2 (`inference/v2/`) replaces the HuggingFace baseline with an entirely hand-rolled serving engine running real **Qwen3-0.6B weights** on a local RTX 4070 Laptop GPU (8GB, fp32):
- **Stage 1 (Forward Pass)**: RMSNorm, RoPE, SwiGLU MLP, and 4D GQA Attention (`repeat_interleave`, per-head `q_norm`/`k_norm`). Bit-for-bit logits match with HuggingFace (12/12 PASS).
- **Stage 2 (KV Cache)**: Contiguous key/value cache appending along `dim=2` with offset causal mask (3/3 PASS).
- **Stage 3 (Paged KV Memory)**: `BlockAllocator` key pool and `BlockTable` atomic slot reservation and translation (`p // block_size`, `p % block_size`) (7/7 PASS).
- **Stage 4 (Continuous Batching Scheduler)**: Iteration-level scheduling loop evicting sequences immediately on EOS and admitting queued requests into freed slots with greedy `bs=8 == bs=1` bit-for-bit equivalence (2/2 PASS).

### Measured Telemetry (RTX 4070 Laptop GPU, fp32)
Command: `uv run benchmarks/v2_benchmark_batching.py`

| Policy | Throughput (tok/s) | P50 Latency (s) | P95 Latency (s) | P99 Tail Latency (s) | Makespan (s) |
|---|---|---|---|---|---|
| **Static Batching** | 4.7 | 23.633 | 38.552 | 38.995 | 54.908 |
| **Continuous Batching** | **8.7** | **7.906** | **11.485** | **13.140** | **29.599** |

- **P50 Latency**: **66.5% drop** (23.63s $\rightarrow$ 7.91s)
- **P99 Tail Latency**: **66.3% drop** (39.00s $\rightarrow$ 13.14s)
- **Throughput**: **+85.1%** (4.7 $\rightarrow$ 8.7 tok/s)
- Verified claims logged in [`CLAIMS.md`](../../CLAIMS.md). Full design details in [`inference/v2/README.md`](inference/v2/README.md).
