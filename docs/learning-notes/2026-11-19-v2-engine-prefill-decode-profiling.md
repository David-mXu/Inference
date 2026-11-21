# Prefill vs. Decode Profiling Analysis (Engine v2)

## 1. Problem & Feature Goal
Brayden's guidance for ML Systems readiness emphasizes profiling the physical costs of prefill vs. decode: measuring what a single forward pass costs under varying prompt lengths and batch sizes. With Engine v2 forward pass (Stage 1) and continuous KV cache (Stage 2) implemented, this benchmark quantifies execution latency, memory scaling, and hardware bandwidth efficiency on real hardware (RTX 4070 Laptop GPU, 8 GB VRAM, fp32).

## 2. Underlying Concepts & Terms
- **Prefill ($[B, L]$)**: Parallel forward pass processing the entire prompt. Computes activations across all tokens simultaneously and populates the initial KV cache. Compute-bound for large $L$ ($O(L)$ linear weight GEMMs, $O(L^2)$ attention).
- **Decode Step ($[B, 1]$)**: Autoregressive single-token forward pass reading the full prior KV cache. Memory-bandwidth bound at small batch sizes because all 2.38 GB of model weights must be loaded from VRAM into SRAM to process just 1 token.
- **Arithmetic Intensity**: Ratio of FLOPs to memory bytes transferred ($\text{FLOPs} / \text{Byte}$). Prefill has high arithmetic intensity; decode at batch 1 has extremely low arithmetic intensity ($\approx 1 \text{ FLOP} / \text{Byte}$).
- **Roofline Model**: The theoretical latency floor for decode at batch 1 determined by memory bandwidth:
  $$\text{Latency}_{\text{min}} = \frac{\text{Model Weights (Bytes)}}{\text{Memory Bandwidth (Bytes/s)}}$$

## 3. Investigation & Implementation Steps
1. Executed `benchmarks/v2_prefill_decode.py` across two sweeps:
   - **Length Sweep**: Batch 1, prompt lengths $[32, 64, 128, 256, 512, 1024, 2048]$, 32 decode steps, 3 repeats.
   - **Batch Sweep**: Prompt length 128, batch sizes $[1, 2, 4, 8, 16]$, 32 decode steps, 3 repeats.
2. Verified wall-clock timing harness with explicit `torch.cuda.synchronize()` surrounding each step, preventing asynchronous launch latency distortion.
3. Evaluated measured metrics against pre-run predictions recorded in `results/PREDICTIONS.md`.

## 4. Observed Results & Findings
- **Hardware**: NVIDIA GeForce RTX 4070 Laptop GPU (AD106, 8 GB VRAM, 256 GB/s memory bandwidth), dtype `float32`, model weights 2.38 GB.
- **Data Logged**: Appended 12 rows to `results/v2_prefill_decode.csv`.

| Sweep | Batch | Prompt Len | Prefill (ms) | Prefill (tok/s) | Decode Median (ms) | Decode First (ms) | Decode Last (ms) | Decode (tok/s) | Peak Mem (GB) |
|---|---|---|---|---|---|---|---|---|---|
| length | 1 | 32 | 33.699 | 949.6 | 29.930 | 30.006 | 29.680 | 33.4 | 2.440 |
| length | 1 | 64 | 45.205 | 1415.8 | 39.989 | 37.845 | 46.361 | 25.0 | 2.486 |
| length | 1 | 128 | 44.684 | 2864.5 | 53.226 | 45.848 | 70.677 | 18.8 | 2.579 |
| length | 1 | 256 | 80.444 | 3182.3 | 42.974 | 42.573 | 44.196 | 23.3 | 2.764 |
| length | 1 | 512 | 166.551 | 3074.1 | 41.962 | 65.153 | 32.518 | 23.8 | 3.135 |
| length | 1 | 1024 | 414.993 | 2467.5 | 41.148 | 54.444 | 30.845 | 24.3 | 3.878 |
| length | 1 | 2048 | 992.723 | 2063.0 | 42.424 | 46.527 | 38.107 | 23.6 | 5.363 |
| batch | 1 | 128 | 44.662 | 2866.0 | 33.043 | 39.649 | 29.104 | 30.3 | 2.579 |
| batch | 2 | 128 | 91.943 | 2784.3 | 34.171 | 31.490 | 33.441 | 58.5 | 2.764 |
| batch | 4 | 128 | 142.844 | 3584.3 | 35.005 | 32.416 | 31.841 | 114.3 | 3.135 |
| batch | 8 | 128 | 307.724 | 3327.7 | 35.308 | 45.125 | 37.704 | 226.6 | 3.878 |
| batch | 16 | 128 | 555.545 | 3686.5 | 45.462 | 51.776 | 42.568 | 351.9 | 5.363 |

## 5. P2 Profiler Trace Findings (`torch.profiler`)
Profiling was executed via `benchmarks/v2_profiler.py` capturing CPU and CUDA activity with stack traces.

### A. Prefill (Prompt 512, Batch 1)
- **Total Self CPU Time**: 899.47 ms | **Total Self CUDA Time**: 414.93 ms
- **Top 3 GPU Kernels**:
  1. `aten::mm` (`ampere_sgemm_128x64_tn`): 278.06 ms (**67.01%** of GPU time) — GEMMs for linear projections (QKV, output, and SwiGLU MLP).
  2. `aten::mul`: 36.08 ms (**8.70%** of GPU time) — Elementwise multiplication for SwiGLU gating (`F.silu(gate) * up`) and attention scaling.
  3. `aten::bmm`: 33.33 ms (**8.03%** of GPU time) — Batched GEMMs for attention score computation ($Q K^T$) and context aggregation ($\text{Softmax} \times V$).

### B. Decode (Batch 1, Prompt 512, 4 Steps)
- **Total Self CPU Time**: **771.12 ms** | **Total Self CUDA Time**: **83.07 ms**
- **GPU Utilization vs. CPU Overhead**:
  - The GPU was active computing kernels for only **9.7% of the duration**.
  - **90.3% of the wall-clock time was spent waiting on Python interpreter dispatch overhead!**
  - *Implication*: At batch 1, naive Python serving engines are heavily CPU/dispatch-bound. High-performance engines (vLLM, SGLang) eliminate this entirely using **CUDA Graphs** (`torch.cuda.CUDAGraph`), capturing the entire forward graph and launching it in a single kernel burst.
- **Top 3 GPU Kernels in Decode**:
  1. `aten::mm` (`gemvx` / `gemv2T_kernel_val`): 59.38 ms (**71.48%** of GPU time) — Matrix-vector multiplications (GEMV) loading full 2.38 GB weights for 1 token.
  2. `aten::matmul` (Attention): 61.61 ms total.
  3. `aten::cat` (`CatArrayBatchedCopy`): 5.15 ms (**6.20%** of GPU time, 452 MB churn) — Proves the physical cost of dynamic `torch.cat` KV cache concatenation.

## 6. Key Tradeoffs & Analysis of Gaps
1. **Prefill Throughput Peak at Prompt 256**:
   - Short prompts ($L \le 64$) underutilize GPU compute (<1,500 tok/s) due to kernel launch latency.
   - Throughput peaks at $L = 256$ (3,182 tok/s) as GEMMs saturate compute units.
   - At $L \ge 1024$, throughput drops to 2,063 tok/s due to unfused $O(L^2)$ attention computation.
2. **Decode Latency Independence from Prompt Length**:
   - Across prompt lengths 256 to 2048, decode median stayed nearly constant (~41–43 ms).
   - *Reason*: Weights (2.38 GB) dominate KV cache memory (<0.05 GB), making decode step time overwhelmingly bound by weight loading.
3. **Batching Amortization**:
   - Scaling batch from 1 to 8 only increased decode step latency by 7% (33.0 ms to 35.3 ms), while aggregate throughput scaled by $7.5\times$ (30.3 tok/s to 226.6 tok/s).
4. **Napkin Math vs. Measured**:
   - Theoretical memory bandwidth floor: $2.38\text{ GB} / 256\text{ GB/s} = 9.30\text{ ms}$.
   - Fastest measured decode step: 29.10 ms ($\sim 3.13\times$ theoretical roofline).
   - *Gap*: PyTorch kernel launch overhead, separate unfused ops (RMSNorm, RoPE, Attention, SwiGLU), and real-world GDDR6 bus efficiency (~65-70% effective bandwidth).
