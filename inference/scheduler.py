"""
A request queue with admission control — the smallest thing that is honestly
a "scheduler", and the on-ramp to reading vLLM/SGLang.

Three ideas here that carry directly into real engines:

1. **Requests arrive over time.** Latency is measured from a request's own
   arrival, not from when the GPU happened to get to it. Queueing delay is
   part of what the user experiences, so it has to be part of the number.

2. **Admission control by KV budget.** You cannot admit a request whose KV
   cache will not fit in VRAM. Rather than OOM, it waits. That is what
   "too many requests" should feel like.

3. **The batching policy is swappable.** Static batching runs a batch to
   completion before touching the queue again, so one long request pins the
   whole batch (head-of-line blocking). Continuous batching evicts finished
   rows mid-decode and admits waiting requests into the freed slots. Same
   interface, very different tail latency.

Timing model: GPU work is really executed and really measured, but arrivals
are simulated against a virtual clock that advances by those measured
durations. So a 60-second arrival schedule does not cost 60 seconds of
wall-clock idling, and runs stay reproducible.
"""
import random
from dataclasses import dataclass, field

from inference.engine import run_batch


@dataclass
class Request:
    id: int
    prompt: str
    input_ids: object  # [1, L] tensor on cuda
    arrival_t: float
    gold: float = None

    # Filled in once served.
    wait_t: float = None        # arrival -> its batch starting
    ttft: float = None          # arrival -> first token
    latency: float = None       # arrival -> last token
    tokens: int = 0
    text: str = ""

    @property
    def prompt_len(self):
        return self.input_ids.shape[1]


class BatchPolicy:
    """Decides which queued requests run together."""

    name = "base"

    def form_batch(self, ready, kv_budget_tokens, max_batch_size, max_new_tokens):
        raise NotImplementedError


class StaticBatching(BatchPolicy):
    """
    Take up to max_batch_size requests, run them to completion, then look at
    the queue again.

    The flaw is deliberate and worth seeing: every request in the batch is
    held until the *slowest* one emits EOS, and no waiting request can be
    admitted in the meantime even when rows have gone idle. That is the
    head-of-line blocking continuous batching exists to fix.
    """

    name = "static"

    def form_batch(self, ready, kv_budget_tokens, max_batch_size, max_new_tokens=0.1):
        batch, budget = [], kv_budget_tokens
        for req in ready:
            if len(batch) >= max_batch_size:
                break
            # Worst-case footprint: the whole prompt plus everything it may generate.
            need = req.prompt_len + max_new_tokens # estimate memory required to run
            if need > budget:
                # Does not fit alongside what we already admitted; it waits.
                # (If the batch is empty, the request is bigger than the whole
                # budget and would OOM — surface that rather than hang.)
                if not batch:
                    raise RuntimeError(
                        f"request {req.id} needs {need} KV tokens but the budget is "
                        f"{kv_budget_tokens}. Raise --kv-budget-frac or lower "
                        f"--max-new-tokens."
                    )
                break
            batch.append(req)
            budget -= need
        return batch

class DynamicBatching(BatchPolicy):

    name = "dynamic"

    def __init__(self, max_wait_time=0.05):
        self.max_wait_time = max_wait_time

    def form_batch(self, ready, kv_budget_tokens, max_batch_size, max_new_tokens):
        batch, budget = [], kv_budget_tokens
        for req in ready:
            if len(batch) >= max_batch_size:
                break
            # Worst-case footprint: the whole prompt plus everything it may generate.
            need = req.prompt_len + max_new_tokens
            if need > budget:
                # Does not fit alongside what we already admitted; it waits.
                # (If the batch is empty, the request is bigger than the whole
                # budget and would OOM — surface that rather than hang.)
                if not batch:
                    raise RuntimeError(
                        f"request {req.id} needs {need} KV tokens but the budget is "
                        f"{kv_budget_tokens}. Raise --kv-budget-frac or lower "
                        f"--max-new-tokens."
                    )
                break
            batch.append(req)
            budget -= need
        return batch


class ContinuousBatching(BatchPolicy):
    """
    NOT IMPLEMENTED — this one is yours (after completing Drill 11 & Drill 12).
    It is the highest-value code in the project and the thing that makes
    Phase 2's scheduler reading click.

    The contract:
      * Decode step by step as usual, but after each step find rows that hit
        EOS and *evict* them instead of carrying them to the end of the batch.
        Evicting means slicing that row out of `past_key_values` for every
        layer (each entry is [batch, kv_heads, seq, head_dim], so you are
        indexing dim 0) and out of attention_mask / position_ids.
      * With a slot freed and budget available, prefill a waiting request and
        concatenate its KV into the running cache. The lengths will not match,
        so you must left-pad the newcomer's cache up to the running sequence
        length (or right-pad the running cache down — pick one and be
        consistent with how you build attention_mask).
      * Record each request's latency the moment *it* finishes, not when the
        batch does.

    The payoff: with staggered arrivals, tail latency should drop sharply
    versus StaticBatching at the same throughput. That delta is the entire
    argument for continuous batching, measured on your own GPU.
    """

    name = "continuous"

    def form_batch(self, ready, kv_budget_tokens, max_batch_size, max_new_tokens):
        raise NotImplementedError("TODO (Pillar 3): Implement after Drill 12 toy scheduler")

    def step(self, batch, queue, finished, tick):
        raise NotImplementedError("TODO (Pillar 3): Implement step-by-step eviction & admission")

@dataclass
class RunStats:
    requests: list = field(default_factory=list)
    n_batches: int = 0
    makespan: float = 0.0     # virtual clock at the end
    busy_time: float = 0.0    # time the GPU was actually executing
    peak_mem_gb: float = 0.0
    total_tokens: int = 0

    @property
    def throughput(self):
        return self.total_tokens / self.makespan if self.makespan else 0.0

    @property
    def gpu_utilization(self):
        return self.busy_time / self.makespan if self.makespan else 0.0


def make_arrivals(n, rate, seed=0):
    """
    rate <= 0  -> burst: everything arrives at t=0 (the classic benchmark).
    rate > 0   -> Poisson process at `rate` requests/sec.
    """
    if rate <= 0:
        return [0.0] * n
    rng = random.Random(seed)
    times, t = [], 0.0
    for _ in range(n):
        t += rng.expovariate(rate)
        times.append(t)
    return times


def run(
    model,
    tokenizer,
    requests,
    policy,
    max_batch_size,
    kv_budget_tokens,
    max_new_tokens=128,
):
    """
    Serve every request, advancing a virtual clock by real measured GPU time.
    Mutates each Request in place with its timings and returns RunStats.
    """
    unarrived = sorted(requests, key=lambda r: r.arrival_t)
    queue = []  # arrived, waiting to be served
    stats = RunStats()
    clock = 0.0

    while unarrived or queue:
        # Admit everything that has arrived by now.
        while unarrived and unarrived[0].arrival_t <= clock:
            queue.append(unarrived.pop(0))

        if not queue:
            # GPU is idle waiting on the next arrival — skip ahead to it.
            clock = unarrived[0].arrival_t
            continue

        batch = policy.form_batch(queue, kv_budget_tokens, max_batch_size, max_new_tokens)
        batch_start = clock

        res = run_batch(model, tokenizer, [r.input_ids for r in batch], max_new_tokens)

        for i, req in enumerate(batch):
            req.wait_t = batch_start - req.arrival_t
            req.ttft = req.wait_t + res.ttft
            req.latency = (batch_start + res.finish_times[i]) - req.arrival_t
            req.tokens = res.new_tokens[i]
            req.text = res.texts[i]
            queue.remove(req)

        # Static batching holds every row until the slowest finishes, so the
        # batch occupies the GPU for max(finish_times), not each row's own time.
        batch_duration = max(res.finish_times)
        clock = batch_start + batch_duration
        stats.busy_time += batch_duration
        stats.n_batches += 1
        stats.peak_mem_gb = max(stats.peak_mem_gb, res.peak_mem_gb)
        stats.total_tokens += sum(res.new_tokens)

    stats.requests = sorted(requests, key=lambda r: r.id)
    stats.makespan = clock
    return stats
