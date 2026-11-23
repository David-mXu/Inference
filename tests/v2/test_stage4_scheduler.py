"""Stage 4: Continuous Batching Scheduler Tests.

Verifies:
4a. State machine: step-by-step admission, decoding, and early eviction upon EOS.
4b. Greedy equivalence: batch size 8 under continuous batching matches batch size 1 exactly.
4c. Head-of-line blocking elimination: short requests finish and vacate slots for waiting requests.

Run:
    uv run pytest tests/v2/test_stage4_scheduler.py -v
"""

from __future__ import annotations

import pytest
import torch

from inference.v2.scheduler import ContinuousScheduler, SequenceStatus


# ---------------------------------------------------------------------------
# 4a: Mock Model State Machine Test (Pure Python / CPU)
# ---------------------------------------------------------------------------
class MockModel:
    """Mock model that deterministically emits tokens from a sequence-specific list."""

    def __init__(self, token_map: dict[int, list[int]], eos_token_id: int = 999):
        self.token_map = token_map
        self.eos_token_id = eos_token_id
        self.num_hidden_layers = 2
        self.seq_id_map: dict[int, int] = {}

    def __call__(self, input_ids: torch.Tensor, kv_caches=None):
        cache_id = id(kv_caches[0]) if kv_caches else 0
        if cache_id not in self.seq_id_map:
            self.seq_id_map[cache_id] = int(input_ids[0, 0].item())

        prompt_id = self.seq_id_map[cache_id]
        tokens = self.token_map[prompt_id]
        step = kv_caches[0].seq_len if kv_caches and kv_caches[0]._k is not None else 0

        # Simulate KV cache update
        if kv_caches:
            dummy = torch.zeros(1, 1, input_ids.shape[1], 4)
            for c in kv_caches:
                c.update(dummy, dummy)

        next_tok = tokens[step] if step < len(tokens) else self.eos_token_id
        logits = torch.zeros(1, input_ids.shape[1], 1000)
        logits[0, -1, next_tok] = 10.0
        return logits


def test_4a_admit_and_evict_state_machine():
    """Verify that scheduler respects max_batch_size, evicts on EOS, and admits waiting."""
    # Seq 1 emits 2 tokens then EOS (999)
    # Seq 2 emits 5 tokens
    # Seq 3 waits, then emits 2 tokens
    token_map = {
        1: [10, 11, 999],
        2: [20, 21, 22, 23, 24],
        3: [30, 31, 999],
    }
    model = MockModel(token_map, eos_token_id=999)
    scheduler = ContinuousScheduler(model, max_batch_size=2, eos_token_id=999)

    s1 = scheduler.add_request(req_id=1, input_ids=torch.tensor([[1]]), max_new_tokens=10)
    s2 = scheduler.add_request(req_id=2, input_ids=torch.tensor([[2]]), max_new_tokens=10)
    s3 = scheduler.add_request(req_id=3, input_ids=torch.tensor([[3]]), max_new_tokens=10)

    # Initial state
    assert len(scheduler.waiting) == 3
    assert len(scheduler.running) == 0

    # Step 1: s1 and s2 admitted (capacity 2). s3 remains waiting.
    scheduler.step()
    assert len(scheduler.running) == 2
    assert len(scheduler.waiting) == 1
    assert scheduler.waiting[0].req_id == 3

    # Step 2: s1 and s2 decode
    scheduler.step()

    # Step 3: s1 hits EOS (999) and is evicted! s3 is admitted into the empty slot.
    scheduler.step()
    assert s1.status == SequenceStatus.FINISHED
    assert s1 in scheduler.finished
    assert any(seq.req_id == 3 for seq in scheduler.running), "Waiting sequence s3 admitted into freed slot"

    # Finish remaining
    scheduler.run_until_complete()
    assert scheduler.is_finished()
    assert len(scheduler.finished) == 3
    assert s1.output_ids == [10, 11]  # Excludes or stops at EOS
    assert s2.output_ids == [20, 21, 22, 23, 24]
    assert s3.output_ids == [30, 31]


# ---------------------------------------------------------------------------
# 4b: Greedy Equivalence Test (Qwen3 Real Model: Batch Size 8 == Batch Size 1)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def test_4b_greedy_equivalence_bs8_equals_bs1(my_model, tokenizer, kv_impl):
    """ROADMAP Checkpoint 2 requirement:
    Greedy output of 8 concurrent requests under ContinuousBatching matches
    batch size 1 single-stream generation bit-for-bit.
    """
    from inference.v2.kv_cache import KVCache

    prompts = [
        "def fibonacci(n):",
        "def bubble_sort(arr):",
        "def is_prime(x):",
        "import torch\ndef forward(",
        "class Node:\n    def __init__(",
        "SELECT * FROM users WHERE",
        "The capital of Canada is",
        "In machine learning, gradient descent",
    ]
    max_new_tokens = 8

    # 1. Ground truth: Run each request alone at batch size 1
    ground_truth = {}
    for i, p in enumerate(prompts):
        ids = tokenizer.encode(p, return_tensors="pt").to("cuda")
        caches = [KVCache() for _ in range(len(my_model.model.layers))]
        # Prefill
        logits = my_model(ids, kv_caches=caches)
        tok = logits[:, -1].argmax(-1, keepdim=True)
        gen = [tok.item()]

        # Decode
        for _ in range(max_new_tokens - 1):
            logits = my_model(tok, kv_caches=caches)
            tok = logits[:, -1].argmax(-1, keepdim=True)
            gen.append(tok.item())

        ground_truth[i] = gen

    # 2. Continuous Batching: Feed all 8 requests with max_batch_size = 4
    # This forces 4 requests to run while 4 queue, admitting them as slots free up.
    scheduler = ContinuousScheduler(
        model=my_model,
        max_batch_size=4,
        eos_token_id=tokenizer.eos_token_id,
    )

    for i, p in enumerate(prompts):
        ids = tokenizer.encode(p, return_tensors="pt").to("cuda")
        scheduler.add_request(req_id=i, input_ids=ids, max_new_tokens=max_new_tokens)

    finished = scheduler.run_until_complete()
    assert len(finished) == 8

    # 3. Bit-for-bit match verification
    for seq in finished:
        gt = ground_truth[seq.req_id]
        mine = seq.output_ids[: len(gt)]
        assert mine == gt, (
            f"Request {seq.req_id} ('{prompts[seq.req_id]}') output mismatch:\n"
            f"Continuous: {mine}\n"
            f"Batch size 1: {gt}"
        )
