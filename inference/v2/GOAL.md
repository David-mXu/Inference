# Stage 4 — Continuous batching scheduler

## Goal

Admit waiting requests into free KV slots, evict finished rows mid-decode, and record each
request's latency when that request finishes.

## Deliverable

- `tests/v2/test_stage4_scheduler.py` passes:
  - 4a: admission, decode, and eviction state machine.
  - 4b: greedy output at batch size 8 equals batch size 1.
  - 4c: a short request finishes and frees its slot for a waiting request.
- One command prints p50/p99 latency for static vs continuous batching.

## Definition of done

- New tests fail on the pre-fix code.
- Focused tests pass in fp32.
- `CLAIMS.md` entry with hardware, precision, command, and result.
- `LOG.md` line.
- `inference/v2/README.md` describes the scheduler in your own words.

## Constraints

- Edit only `inference/v2/scheduler.py`, `inference/v2/kv_cache.py`, and `tests/v2/`.
- Do not change Stage 1–3 behavior.
- No bf16.

## Evidence

- Test output, profiler trace, and the p50/p99 table.
