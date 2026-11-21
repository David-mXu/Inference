# P1 timing harness for the v2 engine

## Goal

Brayden's advice was to profile models and really understand prefill vs decode: what one forward pass does in
each phase. You already timed prefill and decode on HuggingFace's model in v1 (`benchmarks/prefill_decode.py`).
Now the forward pass is your own (Stage 1) and so is the cache (Stage 2), so the same measurement on your code
shows costs you wrote yourself. File: [`benchmarks/v2_prefill_decode.py`](../../benchmarks/v2_prefill_decode.py).

## Terms

- **Prefill**: one forward over the whole prompt, `input_ids` shape `[B, L]`. It fills the KV cache and produces
  the first output token.
- **Decode step**: one forward over a single new token per sequence, `[B, 1]`, which reads the whole cache.
- **`torch.cuda.synchronize()`**: CUDA kernels launch *asynchronously*. Python returns as soon as a kernel is
  queued, not when it finishes. Without a sync, `perf_counter` measures how fast Python queues work, not how
  long the GPU takes to do it.

## Decisions

1. **Wall clock with a sync on both sides, not CUDA events.** CUDA events time the GPU stream. Wall clock with
   syncs times everything a step costs, including Python and kernel-launch overhead. For a small model at
   batch 1 that overhead could be a real part of the step, and leaving it out would hide it.
2. **Random token ids.** A forward pass does the same work whatever the token values are; only the shapes
   matter. That saves a tokenizer and a prompt set.
3. **Medians.** Prefill is repeated `--repeats` times and decode runs `--decode-steps` steps; each is reported as
   a median, so one slow step (for example, the allocator growing) doesn't skew the result. `decode_ms_first` and
   `decode_ms_last` are also recorded, because a single median could hide a trend across steps.
4. **Two separate sweeps, not a full grid.** Prompt length at batch 1, then batch size at a fixed length.
   Changing one variable at a time keeps each curve readable.
5. **The harness contains no conclusions.** It records numbers. What the curves mean goes in
   `results/PREDICTIONS.md`, written by you, before the run.
6. **CSV columns follow the `CLAIMS.md` rule**: GPU name, dtype and a timestamp travel with every row.

## Verification

- Smoke run at the largest sizes in the default sweep (prompt 2048 at batch 1, batch 16 at prompt 128),
  1 repeat, 4 decode steps: exit 0, 3 rows written, no out-of-memory error on the 8 GB card. That run's numbers
  went to a scratch file and were not read, so your predictions aren't biased.
- At the time of the run, `inference/v2/kv_cache.py` didn't parse (`BlockTable.num_tokens` was mid-edit). The
  smoke run loaded a patched copy in memory; your file was not changed. The harness imports `KVCache` from that
  file, so it has to parse before you run P1.

## Open

- P2 (a `torch.profiler` trace per op) is not written yet.
- `KVCache.update` uses `torch.cat`. The stub's docstring asks why real engines preallocate instead.
