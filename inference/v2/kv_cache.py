"""Engine v2, Stages 2-3: KV cache storage.  <-- YOU WRITE THIS FILE

Stage 2 (KVCache): the simplest correct cache, one per layer per sequence batch.
Stage 3 (BlockAllocator, BlockTable): the bookkeeping half of PagedAttention.
KV memory is cut into fixed-size blocks; each sequence owns a list of block ids
(its block table) rather than one contiguous slab. That's what lets continuous
batching admit and evict sequences without fragmenting GPU memory.

Tests: `uv run pytest tests/v2 -v`
"""

from __future__ import annotations

import torch


# ---------------------------------------------------------------------------
# Stage 2: contiguous KV cache
# ---------------------------------------------------------------------------
class KVCache:
    """Holds one layer's past keys/values: k, v each [B, H_kv, T_past, D].

    update(k_new, v_new) appends along the sequence dim and returns the FULL
    (k, v) including the new tokens, so attention can use them directly.
    seq_len is T_past (0 before the first update).

    First version: torch.cat is fine. (Later question to think about: why do
    real engines preallocate instead of concatenating every step?)
    """

    def __init__(self) -> None:
        raise NotImplementedError("2a KVCache.__init__")

    @property
    def seq_len(self) -> int:
        raise NotImplementedError("2a KVCache.seq_len")

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError("2a KVCache.update")


# ---------------------------------------------------------------------------
# Stage 3: paged KV bookkeeping (pure Python, no tensors yet)
# ---------------------------------------------------------------------------
class OutOfBlocks(RuntimeError):
    """Raised when the allocator has no free blocks. The scheduler catches this
    to decide 'don't admit' or 'preempt someone'."""


class BlockAllocator:
    """Hands out integer block ids in [0, num_blocks).

    allocate() -> int        raises OutOfBlocks when none are free
    free(block_id) -> None   raises ValueError on double-free or unknown id
    num_free -> int
    """

    def __init__(self, num_blocks: int) -> None:
        raise NotImplementedError("3a BlockAllocator.__init__")

    @property
    def num_free(self) -> int:
        raise NotImplementedError("3a BlockAllocator.num_free")

    def allocate(self) -> int:
        raise NotImplementedError("3a BlockAllocator.allocate")

    def free(self, block_id: int) -> None:
        raise NotImplementedError("3a BlockAllocator.free")


class BlockTable:
    """One sequence's view of paged KV memory.

    Token at logical position p lives in block blocks[p // block_size],
    at offset p % block_size inside that block.

    append_tokens(n) -> list[tuple[int, int]]
        Reserve slots for n new tokens, grabbing blocks from the allocator only
        when the current last block is full. Returns (block_id, offset) for each
        new token, in order. If the allocator runs out midway, raise OutOfBlocks
        and leave the table exactly as it was (no half-appended state).
    free_all() -> None
        Return every block to the allocator; num_tokens goes back to 0.
    """

    def __init__(self, allocator: BlockAllocator, block_size: int) -> None:
        raise NotImplementedError("3b BlockTable.__init__")

    @property
    def num_tokens(self) -> int:
        raise NotImplementedError("3b BlockTable.num_tokens")

    @property
    def blocks(self) -> list[int]:
        raise NotImplementedError("3b BlockTable.blocks")

    def append_tokens(self, n: int) -> list[tuple[int, int]]:
        raise NotImplementedError("3b BlockTable.append_tokens")

    def free_all(self) -> None:
        raise NotImplementedError("3b BlockTable.free_all")
