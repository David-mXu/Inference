# Engine v2 Scaffold: Testing a Hand-Written Model Against the Real One

**Date:** 2026-11-07
**Scope:** Started engine v2 (`inference/v2/`) in this repo: config, weight loader, a 22-test harness, and stubs for David to implement.

---

## 1. Goal

v1 drives HuggingFace's model, so it can't control how the KV cache sits in memory. That blocks paged KV caching and makes continuous batching a padding-and-slicing mess (the reason `ContinuousBatching` in `inference/scheduler.py` stalled). v2 replaces HF's forward pass with a hand-written Qwen3 that loads the real Qwen3-0.6B weights. The engine then owns the KV layout.

The constraint: David writes the model himself (the Resume Defense rule), so the scaffold had to make "is my code right?" instant and unambiguous, without giving away the answers.

## 2. Key concept: differential testing against a reference

There's no spec to test a transformer layer against. But there is a known-correct implementation: HuggingFace's. **Differential testing** means feeding the same input to two implementations and checking that their outputs match.
- Each of your modules gets HF's weights for that module (`load_state_dict(strict=True)`) and the same random input.
- Everything runs in **fp32**, so any mismatch is a bug rather than bf16 rounding noise.
- Tests go from small to large (RMSNorm → RoPE → MLP → attention → decoder layer → full logits → 20 greedy tokens). The first failure points at the smallest broken piece.

`strict=True` matters. If a module is named `qproj` instead of `q_proj`, loading fails with a list of missing and unexpected keys. Without it, that layer would silently keep random weights and the failure would show up much later as "logits are wrong" with no clue why.

## 3. Steps, evidence, decisions

1. **Read the real architecture before designing anything.** Read `transformers/models/qwen3/modeling_qwen3.py` and the checkpoint's tensor names and shapes.
   - Evidence: `q_proj` is `[2048, 1024]` and `k_proj` is `[1024, 1024]`. That's 16 query heads and 8 KV heads of `head_dim` 128, which is grouped-query attention (GQA). Note 16 × 128 ≠ hidden 1024.
   - There are per-head `q_norm` / `k_norm` RMSNorms that Llama doesn't have.
   - RoPE uses the "rotate half" convention (split the head dim into halves, not interleaved pairs).
   - All of these went into the stub docstrings.
2. **Split provided harness vs student code.** I wrote `config.py`, `loader.py` and `tests/v2/`. `model.py` and `kv_cache.py` are stubs that raise `NotImplementedError("1a RMSNorm.forward")`. A pytest hook turns those into `SKIPPED (TODO 1a ...)`, so the test run reads like the drill runner.
3. **Memory on 8 GB.** The loader reads the checkpoint to the CPU first and ties `lm_head` to `embed_tokens`, so the GPU never holds the checkpoint and the model at the same time. Measured peak with HF reference + student model in fp32: **5.39 GB**.
4. **Test the tests.** I wrote a throwaway correct implementation outside the repo, pointed the suite at it via `V2_IMPL` / `V2_KV_IMPL`, and then made five copies, each with one planted bug.

## 4. Verification (observed)

| Run | Result |
|---|---|
| Stubs as shipped | 22 skipped, each with its TODO label |
| Throwaway correct implementation | 22 passed |
| Bug: GQA via `.repeat` instead of `repeat_interleave` | caught (1d attention onward) |
| Bug: causal mask not offset by cache length | caught only by 2b/2c, the cache tests |
| Bug: RoPE on interleaved pairs instead of halves | caught (1b apply_rope onward) |
| Bug: missing q/k norm | caught (1d onward) |
| Bug: block table grabs blocks then fails (non-atomic) | **missed at first** → test rewritten → caught |

- **The miss, explained.** The original test needed one more block with zero free, so allocation failed before anything changed and the buggy version passed. The rewritten test needs **two** more blocks with only **one** free, so a non-atomic version visibly grabs one before failing. Lesson: a test only catches bugs that its inputs can trigger.
- **Tolerance calibration.** The correct implementation's full-logit error vs HF was **1.6e-5** (batched: 5.1e-5). The limit was first 5e-3, about 300× loose, and was tightened to **1e-3**, which still leaves ~20× headroom for honest differences (e.g. a hand-written softmax vs PyTorch's fused SDPA kernel).
- The reference implementation was deleted after validation (`~/.cache/v2-selftest/`).

## 5. Tradeoffs and open items
- Stages 3c (paged attention), 4 (continuous batching) and 5 (benchmark) are deliberately undesigned. Their interfaces should come out of what's learned in stages 1–3.
- Comparing against HF only works while there's a reference. Once paging and batching start, the reference becomes "v2 with batch size 1 and no paging", which is the equivalence test planned for Stage 4.
- Your shell has a stale `VIRTUAL_ENV=.../ML/Interference/.venv` (an old path). `uv run` ignores it with a warning, but `deactivate` or a new shell clears it.
