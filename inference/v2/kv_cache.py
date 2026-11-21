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
        self._k = None
        self._v = None

    @property
    def seq_len(self) -> int:
        return 0 if self._k is None else self._k.shape[2]

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self._k is None:
            self._k = k_new
            self._v = v_new
        else:
            self._k = torch.cat((self._k, k_new), dim=2)
            self._v = torch.cat((self._v, v_new), dim=2)

        return self._k, self._v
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
        
        self.num_blocks = num_blocks
        self._free_blocks = set(range(num_blocks))

    @property
    def num_free(self) -> int:
        return len(self._free_blocks)

    def allocate(self) -> int:
        if not self._free_blocks:
            raise OutOfBlocks 
        
        block_id = self._free_blocks.pop()
        return block_id
        
    def free(self, block_id: int) -> None:
        # either 1. its already free 2. input is invalid (too large, too small, not a number) 3. we free the block (adding it back to set of free blocks)
        if block_id in self._free_blocks:
            raise ValueError("block is already freed")

        if not isinstance(block_id, int) or block_id < 0 or block_id >= self.num_blocks: # block id is integer, index of block
            raise ValueError("unknown block id")

        self._free_blocks.add(block_id)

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
        self.allocator = allocator
        self.block_size = block_size # how many tokens in one block
        self._blocks: list[int] = [] # list to hold the blocks
        self._num_tokens: int = 0 # total number of tokens (important because blocks can be partially full)

    @property
    def num_tokens(self) -> int:
        return self._num_tokens

    @property
    def blocks(self) -> list[int]:
        return list(self._blocks)

    def append_tokens(self, n: int) -> list[tuple[int, int]]:
        if n < 0:
            raise ValueError("n must be non-negative")
        if n == 0:
            return []

        new_total = self._num_tokens + n
        needed_blocks = (new_total + self.block_size - 1) // self.block_size
        additional_needed = needed_blocks - len(self._blocks)

        if self.allocator.num_free < additional_needed:
            raise OutOfBlocks("Not enough free blocks in allocator")

        for _ in range(additional_needed):
            self._blocks.append(self.allocator.allocate())

        slots = []
        for p in range(self._num_tokens, new_total):
            block_idx = p // self.block_size
            offset = p % self.block_size
            slots.append((self._blocks[block_idx], offset))

        self._num_tokens = new_total
        return slots

    def free_all(self) -> None:
        for b in self._blocks:
            self.allocator.free(b)
        self._blocks.clear()
        self._num_tokens = 0
        