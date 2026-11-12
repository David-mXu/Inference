"""Stage 3: paged-KV bookkeeping (pure Python, no GPU).

Run:  uv run pytest tests/v2/test_stage3_paged.py -v
"""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------- 3a allocator
def test_3a_allocates_distinct_blocks_until_empty(kv_impl):
    alloc = kv_impl.BlockAllocator(4)
    got = [alloc.allocate() for _ in range(4)]
    assert sorted(got) == [0, 1, 2, 3]
    assert alloc.num_free == 0
    with pytest.raises(kv_impl.OutOfBlocks):
        alloc.allocate()


def test_3a_freed_blocks_are_reused(kv_impl):
    alloc = kv_impl.BlockAllocator(2)
    a, _ = alloc.allocate(), alloc.allocate()
    alloc.free(a)
    assert alloc.num_free == 1
    assert alloc.allocate() == a


def test_3a_rejects_double_free_and_unknown_ids(kv_impl):
    alloc = kv_impl.BlockAllocator(3)
    b = alloc.allocate()
    alloc.free(b)
    with pytest.raises(ValueError):
        alloc.free(b)
    with pytest.raises(ValueError):
        alloc.free(99)


# ---------------------------------------------------------------- 3b block table
def test_3b_slot_mapping(kv_impl):
    alloc = kv_impl.BlockAllocator(8)
    table = kv_impl.BlockTable(alloc, block_size=4)
    first = table.append_tokens(3)
    b0 = table.blocks[0]
    assert first == [(b0, 0), (b0, 1), (b0, 2)]
    assert len(table.blocks) == 1, "3 tokens fit in one block of 4"

    second = table.append_tokens(3)
    b1 = table.blocks[1]
    assert second == [(b0, 3), (b1, 0), (b1, 1)], "fill the partial block before taking a new one"
    assert table.num_tokens == 6 and alloc.num_free == 6


def test_3b_free_all_returns_blocks(kv_impl):
    alloc = kv_impl.BlockAllocator(4)
    table = kv_impl.BlockTable(alloc, block_size=2)
    table.append_tokens(7)  # needs 4 blocks
    assert alloc.num_free == 0
    table.free_all()
    assert alloc.num_free == 4 and table.num_tokens == 0 and table.blocks == []


def test_3b_out_of_blocks_leaves_table_unchanged(kv_impl):
    alloc = kv_impl.BlockAllocator(3)
    table = kv_impl.BlockTable(alloc, block_size=4)
    table.append_tokens(5)  # 2 blocks used, 1 block free, 3 free slots left in block 2
    before = (list(table.blocks), table.num_tokens, alloc.num_free)
    with pytest.raises(kv_impl.OutOfBlocks):
        # needs 2 more blocks but only 1 is free: a naive version grabs the 1, then fails
        table.append_tokens(8)
    assert (list(table.blocks), table.num_tokens, alloc.num_free) == before, "no half-appended state"
    assert table.append_tokens(3)  # but the remaining free slots still work


def test_3b_two_sequences_never_share_a_block(kv_impl):
    alloc = kv_impl.BlockAllocator(6)
    a = kv_impl.BlockTable(alloc, block_size=4)
    b = kv_impl.BlockTable(alloc, block_size=4)
    for _ in range(3):
        a.append_tokens(4)
        b.append_tokens(3)
    assert not set(a.blocks) & set(b.blocks)
