# Engine v2: own forward pass → paged KV → continuous batching

v1 (`inference/engine.py`, `inference/scheduler.py`) drives HuggingFace's model and can't
change how the KV cache is laid out in memory. v2 replaces HF's forward pass with a
hand-written Qwen3 that loads the **real Qwen3-0.6B weights**, so the engine owns the
KV cache layout. That is the prerequisite for paged KV and continuous batching without
padding hacks. v1 stays as the **baseline** for the final benchmark.

This is a **timeboxed on-ramp** to SGLang contributions (plan: `~/Programming/ML/ROADMAP.md`).

**Updated 2026-11-10.** Dates and order are owned by `ROADMAP.md`; this file owns stage status.
- Path: Stage 1 → Stage 2 → Stage 4 on the contiguous cache → one benchmark table → freeze on **2027-02-28**.
- Stage 3 (paging bookkeeping) was optional; un-parked 2026-11-19 because you're ahead of plan. Finish 3b, then Stage 4.
- The two "Gate: Drill" rows below no longer apply. The stage tests are the gate.
- fp32 only. There is no bf16 test in `tests/v2`, so ignore the bf16 notes in the table.
- There are 22 tests: Stage 1 has 12, Stage 2 has 3, Stage 3 has 7.

## How to work

```bash
cd ~/Programming/ML/inference/custom-engine
uv run pytest tests/v2 -v                 # everything
uv run pytest tests/v2 -v -k 1a           # just one piece
```

- `SKIPPED (TODO 1a RMSNorm.forward)` = stub not written yet.
- `FAILED ... max |error| = 3.1e-01 > 1e-05` = written but wrong; the number tells you how wrong.
- Each of your modules gets the same weights and the same input as the matching HF module,
  in fp32. A correct implementation lands around 1e-5 on the full logits; the limit is 1e-3.

You write `model.py` and `kv_cache.py`. The harness (`config.py`, `loader.py`, `tests/v2/`)
is provided. Its tests were checked against a throwaway known-good implementation and
five planted bugs, so a FAIL means a real bug in your code, not a flaky test.

## Stages

| Stage | File | Tests / Gate | What you learn & What differentiates it | Done |
|---|---|---|---|---|
| 1a RMSNorm | `model.py` | `test_1a_*` (`fp32` + `bf16` upcast) | `x.float().pow(2).mean(-1, keepdim=True)` before `.to(in_dtype) * self.weight` | `[~]` *(2/2 fp32 pass; add bf16 upcast)* |
| 1b RoPE | `model.py` | `test_1b_*` | position as rotation; HF's half-split convention (also serves as your standalone RoPE drill) | `[ ]` |
| 1c SwiGLU MLP | `model.py` | `test_1c_*` | gated MLP (`gate_proj`, `up_proj`, `down_proj`) | `[ ]` |
| **Gate: Drill 11** | `03_transformers/drill11_kv_cache_gqa.py` | **3/3 PASS required before 1d** | isolate GQA (`repeat_interleave`), KV cache append, and rectangular `(T_new, T_total)` mask first | `[ ]` |
| 1d Attention | `model.py` | `test_1d_*` | 4D batched heads, **GQA**, Qwen3 `q_norm`/`k_norm` (`2048 ≠ 1024`), causal offset mask | `[ ]` |
| 1e Decoder layer | `model.py` | `test_1e_*` | pre-norm residual | `[ ]` |
| 1f Full model | `model.py` | `test_1f_*` (`fp32` + `bf16`) | strict weight loading, tied embeddings, greedy decode | `[ ]` |
| 2 KV cache | `kv_cache.py` + attention | `test_2*` | prefill vs decode; **causal mask offset** by cache length (`tril(diagonal=T_past)`) | `[ ]` |
| 3 Paged bookkeeping | `kv_cache.py` | `test_3*` + Mini-SGLang PR #80 repro | block allocator, block tables, atomic rollback (`GPUQueue` pattern), `page_size > 1` slot invariant | `[ ]` |
| ~~3c Paged GPU kernel~~ | *(Cut — 0 ROI vs tutorial clones)* | — | Cut custom PagedAttention gather kernel; use contiguous KV + pure-Python `BlockTable` bookkeeping | `[x] CUT` |
| **Gate: Drill 12** | `03_transformers/drill12_toy_scheduler.py` | **PASS required before Stage 4** | pure-Python step-level admit/evict state machine without tensor noise | `[ ]` |
| 4 Continuous batching + v1 EOS fixes | `scheduler.py` / `engine.py` | greedy `bs=8 == bs=1` + EOS tests | step-level admit/evict + fix v1 first-token EOS, padded decode steps, and `completion_tokens` | `[ ]` |
| 5 B300 Attribution vs SGLang | `benchmarks/` | 3 diagnostic experiments on 1× B300 | **(1) `torch.profiler` + NVTX waterfall vs SGLang**, **(2) Roofline model**, **(3) Block-size sweep (`1,16,64,256`)** | `[ ]` |

Stages 3c-5 are deliberately undesigned: their interfaces depend on what you learn in 1-3.

## Qwen3-0.6B at a glance

28 layers · hidden 1024 · 16 query heads / 8 KV heads (GQA, 2 queries per KV head) ·
head_dim 128 (note 16×128 = 2048 ≠ 1024) · SwiGLU 3072 · RoPE θ = 1e6 · tied embeddings ·
per-head RMSNorm on q and k (`q_norm`, `k_norm`), a Qwen3 detail Llama doesn't have.
Full checkpoint key list is at the top of `model.py`.
