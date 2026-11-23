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
| 1a RMSNorm | `model.py` | `test_1a_*` | `x.float().pow(2).mean(-1, keepdim=True)` before `* self.weight` | `[x]` *(PASS vs Qwen3 weights)* |
| 1b RoPE | `model.py` | `test_1b_*` | position as rotation; HF's half-split convention (`rotate_half`) | `[x]` *(PASS)* |
| 1c SwiGLU MLP | `model.py` | `test_1c_*` | gated MLP (`gate_proj`, `up_proj`, `down_proj` with `F.silu`) | `[x]` *(PASS)* |
| 1d Attention | `model.py` | `test_1d_*` | 4D batched heads, **GQA** (`repeat_interleave`), Qwen3 `q_norm`/`k_norm`, causal offset mask | `[x]` *(PASS)* |
| 1e Decoder layer | `model.py` | `test_1e_*` | pre-norm residual | `[x]` *(PASS)* |
| 1f Full model | `model.py` | `test_1f_*` | strict weight loading, tied embeddings, greedy decode | `[x]` *(PASS 12/12)* |
| 2 KV cache | `kv_cache.py` | `test_2*` | prefill vs decode; causal mask offset by cache length (`tril[-T_new:]`) | `[x]` *(PASS 3/3)* |
| 3 Paged bookkeeping | `kv_cache.py` | `test_3*` | `BlockAllocator` key pool, `BlockTable` atomic slot mapping (`p // block_size`, `p % block_size`) | `[x]` *(PASS 7/7)* |
| 4 Continuous batching | `scheduler.py` | `test_4*` | iteration-level admit/evict loop; greedy `bs=8 == bs=1` bit-for-bit equivalence | `[x]` *(PASS 2/2)* |

**Total Suite**: **24/24 PASS** (`uv run pytest tests/v2 -q`).

Stages 3c-5 are deliberately undesigned: their interfaces depend on what you learn in 1-3.

## Qwen3-0.6B at a glance

28 layers · hidden 1024 · 16 query heads / 8 KV heads (GQA, 2 queries per KV head) ·
head_dim 128 (note 16×128 = 2048 ≠ 1024) · SwiGLU 3072 · RoPE θ = 1e6 · tied embeddings ·
per-head RMSNorm on q and k (`q_norm`, `k_norm`), a Qwen3 detail Llama doesn't have.
Full checkpoint key list is at the top of `model.py`.
