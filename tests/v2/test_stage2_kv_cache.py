"""Stage 2: KV cache. Decoding with a cache must give the same logits as
re-running the full sequence every step, only faster.

Run:  uv run pytest tests/v2/test_stage2_kv_cache.py -v
"""

from __future__ import annotations

import torch
from _helpers import DEVICE, DTYPE, assert_close


def test_2a_kvcache_appends(kv_impl):
    cache = kv_impl.KVCache()
    assert cache.seq_len == 0
    k1 = torch.randn(2, 8, 5, 128, device=DEVICE, dtype=DTYPE)
    v1 = torch.randn_like(k1)
    k, v = cache.update(k1, v1)
    assert k.shape == (2, 8, 5, 128) and cache.seq_len == 5
    k2, v2 = torch.randn(2, 8, 1, 128, device=DEVICE, dtype=DTYPE), torch.randn(2, 8, 1, 128, device=DEVICE, dtype=DTYPE)
    k, v = cache.update(k2, v2)
    assert k.shape == (2, 8, 6, 128) and cache.seq_len == 6
    assert torch.equal(k[:, :, :5], k1) and torch.equal(v[:, :, 5:], v2), "old tokens first, new tokens appended after"


def _caches(kv_impl, cfg):
    return [kv_impl.KVCache() for _ in range(cfg.num_hidden_layers)]


def test_2b_decode_with_cache_matches_full_forward(my_model, kv_impl, cfg, tokenizer):
    ids = tokenizer("Paged attention is useful because", return_tensors="pt").input_ids.to(DEVICE)
    caches = _caches(kv_impl, cfg)
    with torch.no_grad():
        logits = my_model(ids, kv_caches=caches)  # prefill: whole prompt at once
        seq = ids
        for step in range(12):  # decode: one token at a time
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
            logits = my_model(nxt, kv_caches=caches)
            full = my_model(seq)[:, -1:]
            assert_close(logits, full, 1e-3, f"decode step {step}: cached vs full-recompute logits")
    assert caches[0].seq_len == seq.shape[1]


def test_2c_chunked_prefill_matches_full_forward(my_model, kv_impl, cfg):
    """Prefill in two chunks (T_new > 1 with a non-empty cache). This is where the
    causal mask must be offset by T_past. A plain triu(1) mask fails here."""
    ids = torch.randint(0, cfg.vocab_size, (2, 13), device=DEVICE)
    caches = _caches(kv_impl, cfg)
    with torch.no_grad():
        first = my_model(ids[:, :8], kv_caches=caches)
        second = my_model(ids[:, 8:], kv_caches=caches)
        full = my_model(ids)
    assert_close(torch.cat([first, second], dim=1), full, 1e-3, "chunked prefill vs one-shot")
