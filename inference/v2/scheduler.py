"""Stage 4: Continuous Batching Scheduler for Engine v2.

Unlike static batching (which holds all sequences until the longest one completes),
continuous batching operates at the iteration (step) level:
1. In each step, if running slots are available (< max_batch_size), admit waiting requests.
2. Newly admitted requests run prefill to populate their KV cache and generate their first token.
3. All active requests run one decode step.
4. As soon as a request hits EOS or max_new_tokens, it is immediately evicted, freeing its slot
   for the next waiting request.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import torch

from inference.v2.kv_cache import KVCache


class SequenceStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Sequence:
    req_id: int
    input_ids: torch.Tensor  # [1, L]
    max_new_tokens: int
    arrival_time: float = 0.0
    output_ids: list[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    start_time: float | None = None
    finish_time: float | None = None
    kv_caches: list[KVCache] = field(default_factory=list)

    @property
    def prompt_len(self) -> int:
        return self.input_ids.shape[1]

    @property
    def num_generated(self) -> int:
        return len(self.output_ids)


class ContinuousScheduler:
    """Iteration-level continuous batching scheduler."""

    def __init__(self, model, max_batch_size: int = 4, eos_token_id: int | None = None) -> None:
        self.model = model
        self.max_batch_size = max_batch_size
        self.eos_token_id = eos_token_id

        self.waiting: list[Sequence] = []
        self.running: list[Sequence] = []
        self.finished: list[Sequence] = []
        self.step_count: int = 0

    def add_request(
        self,
        req_id: int,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        arrival_time: float = 0.0,
    ) -> Sequence:
        """Add a new sequence to the waiting queue."""
        seq = Sequence(
            req_id=req_id,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            arrival_time=arrival_time,
            status=SequenceStatus.WAITING,
        )
        self.waiting.append(seq)
        return seq

    def is_finished(self) -> bool:
        """Returns True when all waiting and running requests are finished."""
        return len(self.waiting) == 0 and len(self.running) == 0

    def step(self) -> list[Sequence]:
        """Execute one scheduling iteration.

        1. Admit waiting requests up to max_batch_size and run their prefill.
        2. Decode one token for each running request.
        3. Evict requests that hit EOS or reach max_new_tokens.
        Returns a list of sequences that finished in this step.
        """
        
    def run_until_complete(self, max_steps: int = 1000) -> list[Sequence]:
        """Run step() in a loop until all requests finish."""
        while not self.is_finished() and self.step_count < max_steps:
            self.step()
        return self.finished
