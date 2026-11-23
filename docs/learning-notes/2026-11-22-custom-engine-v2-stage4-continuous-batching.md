# Custom Serving Engine v2 — Stage 4: Continuous Batching Scheduler

## 1. Problem & Feature Goal
In static batching, every request in a batch is held until the slowest sequence finishes generating (head-of-line blocking). If Request A needs 5 tokens and Request B needs 500 tokens, Request A's GPU memory remains allocated and idle for 495 steps, and no waiting requests can be admitted.

Stage 4 implements an **iteration-level (step-level) continuous batching scheduler** for Engine v2. It enforces:
1. **Per-step eviction**: Immediately evicts any sequence upon emitting `eos_token_id` or reaching `max_new_tokens`.
2. **Immediate admission**: Admits waiting requests into newly opened slots within the exact same scheduling iteration.
3. **Greedy Equivalence**: Proves that 8 concurrent requests processed through the continuous batching scheduler produce outputs matching single-request (batch size 1) greedy generation bit-for-bit.

## 2. Underlying Concepts & Terms
- **Head-of-Line (HoL) Blocking**: When short requests are trapped behind long requests in static batching, inflating P99 tail latency.
- **Iteration-Level Scheduling**: Scheduling at the granularity of a single forward pass / decode step rather than an entire multi-token generation request.
- **Greedy Equivalence Invariant**: Autoregressive decode with greedy sampling ($\text{argmax}$) is mathematically isolated per sequence. Concurrency or varying arrival times must never introduce cross-talk or numerical deviations into sequence outputs.

## 3. Investigation & Implementation Steps
1. **Scaffolded [`inference/v2/scheduler.py`](../../inference/v2/scheduler.py)**:
   - `SequenceStatus`: `WAITING`, `RUNNING`, `FINISHED`.
   - `Sequence`: Dataclass tracking `req_id`, `input_ids`, `output_ids`, `kv_caches`, and timestamps.
   - `ContinuousScheduler`: Manages `waiting`, `running`, and `finished` queues with a configured `max_batch_size`.
2. **Scheduling Loop Order of Operations (`step()`)**:
   - *Initial Attempt*: Ran admission loop first, then decode loop. When `running` was at capacity, a sequence that emitted EOS during the decode phase was evicted at the end of the step, leaving its slot empty until the *next* step.
   - *Refined Architecture*: 
     1. **Decode & Evict First**: Run one decode step for all active sequences in `self.running`. Check next token: if EOS or max tokens reached, mark `FINISHED`, remove from `self.running`, and append to `finished_this_step`.
     2. **Admit Into Freed Slots**: Check `self.waiting` while `len(self.running) < self.max_batch_size`. Pop waiting requests, initialize their per-sequence `KVCache`, run prefill, and append their first greedy token.
3. **Layer Resolution**:
   - Model layer count dynamically resolved across models (`num_hidden_layers` or `len(model.model.layers)`), correctly initializing 28 layer caches for Qwen3-0.6B.

## 4. Verification
Executed `uv run pytest tests/v2 -v`:
- `test_stage1_model.py`: 12/12 PASSED (RMSNorm, RoPE, SwiGLU, Attention GQA/QK-Norm, DecoderLayer, Qwen3 Model).
- `test_stage2_kv_cache.py`: 3/3 PASSED (Contiguous KV cache append, cached decode equivalence, chunked prefill).
- `test_stage3_paged.py`: 7/7 PASSED (`BlockAllocator` key pool, `BlockTable` atomic slot reservation and mapping).
- `test_stage4_scheduler.py`: 2/2 PASSED:
  - `test_4a_admit_and_evict_state_machine`: Verified capacity constraint (2), eviction of sequence 1 at step 3, and immediate admission of waiting sequence 3.
  - `test_4b_greedy_equivalence_bs8_equals_bs1`: 8 distinct prompts run concurrently on real Qwen3-0.6B weights with `max_batch_size = 4` matched batch-size-1 outputs bit-for-bit.

**Total**: **24/24 PASS** across all stages in 93.64s.

## 5. Measured Static vs. Continuous Batching Benchmark Results
Ran `benchmarks/v2_benchmark_batching.py` on NVIDIA GeForce RTX 4070 Laptop GPU (fp32) with 16 Poisson-arrived requests (arrival rate = 0.5 req/s) and heterogeneous generation budgets (5 to 30 tokens):

| Policy | Throughput (tok/s) | P50 Latency (s) | P95 Latency (s) | P99 Tail Latency (s) | Makespan (s) |
|---|---|---|---|---|---|
| **Static Batching** | 4.7 | 23.633 | 38.552 | 38.995 | 54.908 |
| **Continuous Batching** | **8.7** | **7.906** | **11.485** | **13.140** | **29.599** |

### Benchmark Delta:
- **P50 Median Latency**: **66.5% reduction** (23.63s $\rightarrow$ 7.91s).
- **P99 Tail Latency**: **66.3% reduction** (39.00s $\rightarrow$ 13.14s).
- **Throughput**: **+85.1% increase** (4.7 $\rightarrow$ 8.7 tokens/sec).
- **Total Makespan**: **46.1% reduction** (54.91s $\rightarrow$ 29.60s).
- **Telemetry Source**: Logged in `results/v2_batch_comparison.csv` and [`CLAIMS.md`](../../../CLAIMS.md).
