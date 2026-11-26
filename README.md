# Inference — Custom LLM Serving Engine & Benchmarks

A from-scratch LLM inference engine (`inference/v2/`) running **Qwen3-0.6B** on a single 8 GB GPU (RTX 4070 Laptop, `fp32`), alongside a HuggingFace baseline (`inference/`) and prefill/decode profiling benchmarks.

Everything in `v2` is written directly with `torch` and `torch.nn.functional`—no `transformers` model code and no `model.generate()`—so the forward pass, KV cache layout, paged block bookkeeping, and continuous batching scheduler are all explicit and measurable.

---

## Quick Start

```bash
uv sync                          # install dependencies + inference package
uv run pytest tests/v2 -q        # run full Engine v2 test suite (24/24 pass)

# Engine v2 benchmarks
uv run benchmarks/v2_benchmark_batching.py   # static vs. continuous batching
uv run benchmarks/v2_prefill_decode.py       # prefill vs. decode length & batch sweeps
uv run benchmarks/v2_profiler.py             # torch.profiler Chrome traces (results/)
```

---

## Engine v2 Architecture (`inference/v2/`)

| File | What it implements | Tests |
|---|---|---|
| `model.py` | Hand-written `Qwen3ForCausalLM` (`RMSNorm`, `RotaryEmbedding` + `apply_rope`, `SwiGLU` MLP, `GQA` Attention with per-head `q_norm`/`k_norm`, strict weight loading, tied embeddings) matching HuggingFace logits within `fp32` tolerance | `12/12` pass |
| `kv_cache.py` | **Stage 2:** Contiguous `KVCache` (`dim=2` append) with offset causal masking (`tril[-T_new:]`). **Stage 3:** `BlockAllocator` free-pool and `BlockTable` slot translation (`p // block_size`, `p % block_size`) with atomic rollback | `10/10` pass |
| `scheduler.py` | **Stage 4:** Iteration-level `ContinuousScheduler` that decodes active requests, evicts finished sequences immediately on EOS, and admits waiting requests in the same step (`bs=8 == bs=1` greedy equivalence) | `2/2` pass |
| `config.py`, `loader.py` | Reads HuggingFace `config.json` and loads `Qwen/Qwen3-0.6B` weights | — |

---

## Measured Results (RTX 4070 Laptop, 8 GB, `fp32`)

### 1. Continuous Batching vs. Static Batching
Command: `uv run benchmarks/v2_benchmark_batching.py` (16 Poisson-arrived requests at `0.5 req/s`, `5–30` generated tokens):

| Policy | Throughput (tok/s) | P50 Latency (s) | P95 Latency (s) | P99 Tail Latency (s) | Makespan (s) |
|---|---:|---:|---:|---:|---:|
| **Static Batching** | 4.7 | 23.633 | 38.552 | 38.995 | 54.908 |
| **Continuous Batching** | **8.7** | **7.906** | **11.485** | **13.140** | **29.599** |

- **P50 Median Latency:** `-66.5%` (`23.63s` $\rightarrow$ `7.91s`)
- **P99 Tail Latency:** `-66.3%` (`39.00s` $\rightarrow$ `13.14s`)
- **Throughput:** `+85.1%` (`4.7` $\rightarrow$ `8.7 tok/s`)

### 2. Prefill vs. Decode Profiling (`torch.profiler`)
Command: `uv run benchmarks/v2_profiler.py` (Prompt `512`, Batch `1`, `fp32`):

- **Prefill (Compute-bound GEMMs + memory-bound unfused ops):**
  - `aten::mm`: `278.06 ms` (`67.01%` GPU time) — linear projections (`450.97 GFLOPs` across 28 layers)
  - `aten::mul`: `36.08 ms` (`8.70%` GPU time) — dominated by post-matmul attention scaling (`q @ k.T * (D ** -0.5)` on `[1, 16, 512, 512]`), RoPE, and SwiGLU
  - `aten::bmm`: `33.33 ms` (`8.03%` GPU time) — attention dot products (`60.13 GFLOPs` across 28 layers)
- **Decode (Memory-bandwidth + Python dispatch bound):**
  - **90.3% CPU dispatch wait** across 4 steps (`771.12 ms` Self CPU vs `83.07 ms` Self CUDA)
  - Fastest decode step on laptop: `29.10 ms` vs `9.30 ms` theoretical weight-read floor (`2.38 GB / 256 GB/s`)
  - **B300 Baseline Comparison:** Running SGLang on 1× NVIDIA B300 (`Qwen2.5-0.5B-Instruct`, `--disable-radix-cache`) hits `0.83 ms` decode step (`~40×` faster than `33.0 ms` laptop decode) and `5.38 ms` cold prefill (`512` tokens)

*(Detailed predictions, measurements, and profiler notes live in [`results/PREDICTIONS.md`](results/PREDICTIONS.md) and `docs/learning-notes/`.)*

---

## v1 Baseline (`inference/` & `benchmarks/sweep.py`)

The original v1 harness drives HuggingFace checkpoints (`AWQ`, `bitsandbytes` NF4/INT8, FP16) for arrival-rate queueing and batch-invariance sweeps:

```bash
uv run benchmarks/sweep.py --models qwen1.5b --batch-sizes 1,2,4,8 --workload chat
uv run benchmarks/sweep.py --models qwen1.5b,qwen1.5b-awq,qwen1.5b-nf4 --batch-sizes 1,4 --workload gsm8k --n 100
uv run benchmarks/sweep.py --models qwen1.5b --batch-sizes 1,8 --arrival-rate 2
uv run benchmarks/report.py
```

| File | Role |
|---|---|
| `inference/engine.py` | Batched prefill + decode loop with left-padding |
| `inference/models.py` | Model registry + quantization loading (`gptqmodel` for AWQ, `bitsandbytes` for NF4/INT8) |
| `inference/scheduler.py` | Request queue, arrival simulation, KV-budget admission control |
| `inference/workloads.py` | Prompt sets, GSM8K loading, answer grading |
| `benchmarks/sweep.py`, `report.py` | Sweep CLI and HTML report generator |
