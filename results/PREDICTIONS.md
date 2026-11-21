# Predictions

Fill in **Prediction** and **Why** before you run anything. After the run, fill in **Measured** and **Gap**
(one line: why it matched, or what you missed). A wrong prediction you can explain is worth more than a right guess.

Setup: RTX 4070 Laptop (8 GB), fp32, your v2 Qwen3-0.6B, `KVCache` from Stage 2.
If you use a hardware number (memory bandwidth, FLOP/s), write where it came from (ROADMAP rule 5).

## P1: prefill vs decode, your v2 model

Command: `uv run benchmarks/v2_prefill_decode.py` (writes `results/v2_prefill_decode.csv`)

### P1a: length sweep (batch 1, prompt 32 to 2048)

| Question | Prediction | Why | Measured | Gap |
|---|---|---|---|---|
| Prompt doubles: what happens to `prefill_ms`? | If the prompt doubles, the prefill time will likely increase, but not necessary double| Since the computations are done in parallel | 33.7ms (32) -> 80.4ms (256) -> 415.0ms (1024) -> 992.7ms (2048) | Flat at short prompts (<128) due to launch overhead; scales >2x per doubling past 256 due to O(N^2) attention |
| What happens to `prefill_tok_s` across the sweep? | The prefill token per second would largely stay pretty similar depending on size of the batch and length of the sweep | This is beacuse prefill is largely done in parallel, as long as the compute of the GPU isn't saturated, it would not result in significant differences | 949.6 (32) -> 3182.3 (peak at 256) -> 2063.0 (2048) | Not flat: climbs 3.3x as GPU cores get saturated at 256, then drops at 1024+ due to quadratic attention compute |
| Does `decode_ms_median` depend on prompt length? | I would say it does | This is because if prompts get larger, the larger the memory bandwidth and memory requirements are. Thus pushing the median to a larger time| 29.9ms (32) -> 43.0ms (256) -> 42.4ms (2048) | Nearly constant (~42ms): 2.38 GB model weights dominate 98% of memory traffic at batch 1, KV cache size is negligible |
| `decode_ms_first` vs `decode_ms_last` within one run | I would say that the decode for teh first token will always be faster than decode for the last token |  This is because the first token to be decoded will always require less memory to be moved since its the first token while the last token will require N-1 of all the tokens to be moved | First: 65.2ms, Last: 32.5ms (at prompt 512) | Opposite: first step is slower due to new shape buffer allocation in PyTorch caching allocator; later steps reuse memory pool |

### P1b: batch sweep (prompt 128, batch 1 to 16)

| Question | Prediction | Why | Measured | Gap |
|---|---|---|---|---|
| Batch doubles: what happens to `decode_ms_median`? | If batch size were to increase, the decode median would also increase| This is because there would be a greater memory requirement, and require more time to move memory back and forth| 33.0ms (b1) -> 35.3ms (b8) -> 45.5ms (b16) | Matched: 8x batch only adds 7% latency because 2.38 GB weight read is amortized across all batch tokens |
| What happens to `decode_tok_s`? | Decode token per second would increase overall | Since this is in regards to throughput, a larger batch would typically result in higher token/s overall since the batches will be decoded in parallel | 30.3 (b1) -> 226.6 (b8) -> 351.9 (b16) | Matched: scales nearly 12x higher throughput because loading weights is reused across all batch sequences |
| Batch doubles: what happens to `prefill_ms`? | When batches double, prefill will likely increase | Since larger number of computations| 44.7ms (b1) -> 91.9ms (b2) -> 307.7ms (b8) -> 555.5ms (b16) | Matched: scales linearly (~2x per doubling) since prefill GEMMs are compute-bound |
| How does `peak_mem_gb` grow with batch, and what is using it? | Peak VRAM usage would grow the highest during decode phase, since VRAM stores: model weights, KV cache (which increases during decode), activation functions, and other temporary calculations stored in memory| I think this is the case beacuse decode is typically what we describe as memory bound, and as the batch increases, the more KV cache it would have to store and more temporary calculations and activations it would have to store resulting in larger peak mem gb as batches increase | 2.58 GB (b1) -> 3.88 GB (b8) -> 5.36 GB (b16) | Peak occurs in prefill (large activation tensors); scales linearly with batch size above 2.38 GB base weights |

### Napkin number (before running)

Fastest one decode step at batch 1 could possibly be, in ms. Show the arithmetic:

> Decode_ms = 1 / token/s
> Decode tok / s = generated / decode time 
> Estimating tps -> 100 tps 
> 1000 / 100 = 10 ms

Measured, and how far off:

> Measured fastest: 29.10 ms (prompt 128, batch 1).
> Hardware roofline floor: 2.38 GB weights / 256 GB/s bandwidth = 9.30 ms.
> Gap: 3.13x slower than theoretical limit due to Python dispatch, unfused kernels (RMSNorm, RoPE, MLP), and bus efficiency (~65-70%). 

## P2: `torch.profiler` trace, your v2 model

(Harness not written yet. Predict now anyway.)

| Question | Prediction | Why | Measured | Gap |
|---|---|---|---|---|
| Top 3 ops by GPU time in one **prefill** step (prompt 512) | | | | |
| Top 3 ops by GPU time in one **decode** step | | | | |
| In decode, is the GPU busy most of the step, or waiting on Python? | | | | |

## P3: SGLang on the B300, same model

| Question | Prediction | Why | Measured | Gap |
|---|---|---|---|---|
| SGLang decode ms/step vs yours (how many times faster?) | | | | |
| Biggest reason for the gap | | | | |
