"""Stage 1: your Qwen3 forward pass vs HuggingFace, piece by piece.

Run:  uv run pytest tests/v2/test_stage1_model.py -v
Order matters for your sanity, not for pytest: get 1a green, then 1b, ...
"""

from __future__ import annotations

import pytest
import torch
from _helpers import DEVICE, DTYPE, assert_close, causal_mask, load_from

torch.manual_seed(0)


def hf_rope(hf_model, b: int, t: int, offset: int = 0):
    pos = (torch.arange(t, device=DEVICE) + offset).expand(b, t)
    dummy = torch.zeros(1, device=DEVICE, dtype=DTYPE)
    return hf_model.model.rotary_emb(dummy, pos)


# ---------------------------------------------------------------- 1a RMSNorm
@pytest.mark.parametrize("which", ["input_layernorm", "q_norm"])
def test_1a_rmsnorm(impl, cfg, hf_model, which):
    layer = hf_model.model.layers[0]
    if which == "q_norm":  # per-head norm: last dim is head_dim, not hidden_size
        ref_mod, dim, shape = layer.self_attn.q_norm, cfg.head_dim, (2, 7, cfg.num_attention_heads, cfg.head_dim)
    else:
        ref_mod, dim, shape = layer.input_layernorm, cfg.hidden_size, (2, 7, cfg.hidden_size)
    mine = load_from(impl.RMSNorm(dim, cfg.rms_norm_eps), ref_mod)
    x = torch.randn(shape, device=DEVICE, dtype=DTYPE) * 3
    assert_close(mine(x), ref_mod(x), 1e-5, f"RMSNorm({which})")


# ---------------------------------------------------------------- 1b RoPE
@pytest.mark.parametrize("offset", [0, 37])
def test_1b_rope_tables(impl, cfg, hf_model, offset):
    rope = impl.RotaryEmbedding(cfg.head_dim, cfg.rope_theta).to(DEVICE)
    assert len(rope.state_dict()) == 0, "inv_freq must be registered with persistent=False"
    b, t = 2, 9
    pos = (torch.arange(t, device=DEVICE) + offset).expand(b, t)
    cos, sin = rope(pos)
    ref_cos, ref_sin = hf_rope(hf_model, b, t, offset)
    assert_close(cos, ref_cos, 1e-5, "cos table")
    assert_close(sin, ref_sin, 1e-5, "sin table")


def test_1b_apply_rope(impl, cfg, hf_model):
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

    b, t = 2, 9
    q = torch.randn(b, cfg.num_attention_heads, t, cfg.head_dim, device=DEVICE, dtype=DTYPE)
    k = torch.randn(b, cfg.num_key_value_heads, t, cfg.head_dim, device=DEVICE, dtype=DTYPE)
    cos, sin = hf_rope(hf_model, b, t)
    q_ref, k_ref = apply_rotary_pos_emb(q, k, cos, sin)
    q_mine, k_mine = impl.apply_rope(q, k, cos, sin)
    assert_close(q_mine, q_ref, 1e-5, "rotated q")
    assert_close(k_mine, k_ref, 1e-5, "rotated k")


# ---------------------------------------------------------------- 1c MLP
def test_1c_mlp(impl, cfg, hf_model):
    ref = hf_model.model.layers[0].mlp
    mine = load_from(impl.MLP(cfg.hidden_size, cfg.intermediate_size), ref)
    x = torch.randn(2, 7, cfg.hidden_size, device=DEVICE, dtype=DTYPE)
    assert_close(mine(x), ref(x), 1e-4, "MLP")


# ---------------------------------------------------------------- 1d Attention
def test_1d_attention(impl, cfg, hf_model):
    ref = hf_model.model.layers[0].self_attn
    mine = load_from(impl.Attention(cfg), ref)
    b, t = 2, 11
    x = torch.randn(b, t, cfg.hidden_size, device=DEVICE, dtype=DTYPE)
    cos, sin = hf_rope(hf_model, b, t)
    expected, _ = ref(x, position_embeddings=(cos, sin), attention_mask=causal_mask(t))
    assert_close(mine(x, cos, sin), expected, 1e-4, "Attention")


def test_1d_attention_is_causal(impl, cfg, hf_model):
    """Changing the LAST token must not change any earlier output."""
    mine = load_from(impl.Attention(cfg), hf_model.model.layers[0].self_attn)
    b, t = 1, 8
    x = torch.randn(b, t, cfg.hidden_size, device=DEVICE, dtype=DTYPE)
    x2 = x.clone()
    x2[:, -1] += 5.0
    cos, sin = hf_rope(hf_model, b, t)
    y1, y2 = mine(x, cos, sin), mine(x2, cos, sin)
    assert_close(y2[:, :-1], y1[:, :-1], 1e-5, "earlier positions after editing the last token (future leak?)")


# ---------------------------------------------------------------- 1e Decoder layer
def test_1e_decoder_layer(impl, cfg, hf_model):
    ref = hf_model.model.layers[3]
    mine = load_from(impl.DecoderLayer(cfg), ref)
    b, t = 2, 11
    x = torch.randn(b, t, cfg.hidden_size, device=DEVICE, dtype=DTYPE)
    cos, sin = hf_rope(hf_model, b, t)
    expected = ref(x, attention_mask=causal_mask(t), position_embeddings=(cos, sin))
    assert_close(mine(x, cos, sin), expected, 1e-4, "DecoderLayer")


# ---------------------------------------------------------------- 1f Full model
def test_1f_logits_match_hf(my_model, hf_model, tokenizer):
    ids = tokenizer("The capital of France is", return_tensors="pt").input_ids.to(DEVICE)
    with torch.no_grad():
        mine = my_model(ids)
        ref = hf_model(ids).logits
    assert_close(mine, ref, 1e-3, "logits (1 prompt)")


def test_1f_logits_batched(my_model, hf_model, cfg):
    ids = torch.randint(0, cfg.vocab_size, (3, 16), device=DEVICE)
    with torch.no_grad():
        mine = my_model(ids)
        ref = hf_model(ids).logits
    assert_close(mine, ref, 1e-3, "logits (batch of 3)")


def test_1f_greedy_generation_matches_hf(my_model, hf_model, tokenizer):
    """20 greedy tokens, recomputing the full sequence each step (no cache yet)."""
    prompt = tokenizer("def fibonacci(n):", return_tensors="pt").input_ids.to(DEVICE)
    mine_ids, ref_ids = prompt.clone(), prompt.clone()
    with torch.no_grad():
        for _ in range(20):
            nxt = my_model(mine_ids)[:, -1].argmax(-1, keepdim=True)
            mine_ids = torch.cat([mine_ids, nxt], dim=1)
            nxt_ref = hf_model(ref_ids).logits[:, -1].argmax(-1, keepdim=True)
            ref_ids = torch.cat([ref_ids, nxt_ref], dim=1)
    assert mine_ids.tolist() == ref_ids.tolist(), (
        f"\nmine: {tokenizer.decode(mine_ids[0])!r}\n  hf: {tokenizer.decode(ref_ids[0])!r}"
    )
