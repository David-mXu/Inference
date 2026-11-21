"""Engine v2, Stage 1: your own Qwen3 forward pass.  <-- YOU WRITE THIS FILE

Every class here is a stub. Replace each `raise NotImplementedError(...)` with real
code, then run the tests:

    uv run pytest tests/v2 -v

A stub that still raises shows up as SKIPPED with its TODO label. A wrong
implementation shows up as FAILED with the max error vs HuggingFace.

RULES OF THE GAME
- Attribute names MUST match the checkpoint keys, so the loader can do a strict
  `load_state_dict`. The full key list for layer 0 is:

    model.embed_tokens.weight                 [151936, 1024]
    model.layers.0.input_layernorm.weight     [1024]
    model.layers.0.self_attn.q_proj.weight    [2048, 1024]   # 16 heads * 128
    model.layers.0.self_attn.k_proj.weight    [1024, 1024]   #  8 kv heads * 128
    model.layers.0.self_attn.v_proj.weight    [1024, 1024]
    model.layers.0.self_attn.o_proj.weight    [1024, 2048]
    model.layers.0.self_attn.q_norm.weight    [128]          # RMSNorm over head_dim!
    model.layers.0.self_attn.k_norm.weight    [128]
    model.layers.0.post_attention_layernorm.weight [1024]
    model.layers.0.mlp.gate_proj.weight       [3072, 1024]
    model.layers.0.mlp.up_proj.weight         [3072, 1024]
    model.layers.0.mlp.down_proj.weight       [1024, 3072]
    model.norm.weight                         [1024]
    lm_head.weight                            [151936, 1024]

  (nn.Linear stores weight as [out_features, in_features]. No biases anywhere.)
- Any buffer that is NOT in the checkpoint (e.g. RoPE's inv_freq) must be
  registered with `persistent=False`, or the strict load will complain.
- No calls into `transformers`. torch + torch.nn.functional only.

Shape legend: B batch, T sequence length, C hidden_size (1024), H query heads (16),
H_kv kv heads (8), D head_dim (128), V vocab.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: F401  (you will want it)

from inference.v2.config import Qwen3Config
from inference.v2.kv_cache import KVCache


# ---------------------------------------------------------------------------
# 1a. RMSNorm  (Drill 09 TODO 1, now checked against real weights)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """y = weight * x / sqrt(mean(x^2 over last dim) + eps)

    Gotcha that HF gets right: do the mean-square in float32 and cast back to the
    input dtype *before* multiplying by weight. In bf16 this matters a lot.
    """

    def __init__(self, dim: int, eps: float = 1e-6): # dim = dim to be normalized
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))  # name fixed by the checkpoint
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        
        variance = x.float().pow(2).mean(dim=-1, keepdim=True)
        x_hat = x.float() * (1.0 / torch.sqrt(variance + self.eps))

        return x_hat * self.weight 


# ---------------------------------------------------------------------------
# 1b. Rotary position embeddings (RoPE)
# ---------------------------------------------------------------------------
class RotaryEmbedding(nn.Module):
    """Precomputes the rotation frequencies and turns positions into (cos, sin).

    inv_freq[i] = 1 / theta^(2i / D) for i in [0, D/2). Register it as a
    non-persistent buffer.

    forward(position_ids [B, T]) -> (cos, sin), each [B, T, D], float32.
    HF convention: angles = position * inv_freq gives [B, T, D/2]; then
    the D-wide table is the D/2 angles concatenated with themselves.
    """

    def __init__(self, head_dim: int, theta: float):
        super().__init__()

        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        angles = position_ids[..., None].float() * self.inv_freq
        angles = torch.cat([angles, angles], dim=-1) # dupes the angles
        
        return angles.cos(), angles.sin()

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split the last dim into halves (x1, x2) and return cat(-x2, x1).""" # splits the angles again
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]

    return torch.cat([-x2, x1], dim=-1)
    

def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """q: [B, H, T, D], k: [B, H_kv, T, D], cos/sin: [B, T, D].

    x_rot = x * cos + rotate_half(x) * sin  -- cos/sin need a head axis to broadcast.
    Return (q_rot, k_rot) in q's dtype.
    """            
    # transforming cos/sin -> B 1 T D
    cos = cos[:,None,:,:]
    sin = sin.unsqueeze(1)
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin

    return (q_rot.to(q.dtype), k_rot.to(k.dtype))


# ---------------------------------------------------------------------------
# 1c. SwiGLU MLP  (Drill 09 TODO 2)
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """down_proj( silu(gate_proj(x)) * up_proj(x) ). Names: gate_proj, up_proj, down_proj."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# ---------------------------------------------------------------------------
# 1d. Attention with GQA + Qwen3's per-head q/k norm  (Drill 09 TODO 3 + Drill 11)
# ---------------------------------------------------------------------------
class Attention(nn.Module):
    """Causal self-attention.

    Order of operations (this order is what the weights were trained with):
      1. q = q_proj(x) -> view [B, T, H, D]    -> q_norm  -> transpose to [B, H, T, D]
         k = k_proj(x) -> view [B, T, H_kv, D] -> k_norm  -> transpose
         v = v_proj(x) -> view [B, T, H_kv, D]            -> transpose
      2. RoPE on q and k (not v).
      3. Stage 2 only: if kv_cache is given, k, v = kv_cache.update(k, v)
      4. GQA: each KV head serves H // H_kv query heads (repeat_interleave on the head dim).
      5. softmax(q k^T / sqrt(D) + causal mask) v
         Causal with a cache: query i (of T_new) sits at absolute position
         T_past + i, so it may see keys 0..T_past+i. Plan for this now.
      6. transpose back, reshape [B, T, H*D], o_proj.

    Names: q_proj, k_proj, v_proj, o_proj, q_norm, k_norm.
    """

    def __init__(self, cfg: Qwen3Config):
        super().__init__()
        
        self.head_dim = cfg.head_dim 
        self.num_attention_heads = cfg.num_attention_heads
        self.num_key_value_heads = cfg.num_key_value_heads
        self.num_kv_groups = cfg.num_kv_groups

        self.q_proj = nn.Linear(
            cfg.hidden_size,
            cfg.num_attention_heads * cfg.head_dim,                                                                                         
            bias=False,
        )

        self.k_proj = nn.Linear(
            cfg.hidden_size,
            cfg.num_key_value_heads * cfg.head_dim,
            bias=False,
        )

        self.v_proj = nn.Linear(
            cfg.hidden_size,
            cfg.num_key_value_heads * cfg.head_dim,
            bias=False,
        )

        self.o_proj = nn.Linear(
            cfg.num_attention_heads * cfg.head_dim,
            cfg.hidden_size,
            bias=False,
        )

        self.q_norm = RMSNorm(
            cfg.head_dim,
            cfg.rms_norm_eps,
        )

        self.k_norm = RMSNorm(
            cfg.head_dim,
            cfg.rms_norm_eps,
        )


    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:

        B, T_new, _ = x.shape
        H = self.num_attention_heads
        H_kv = self.num_key_value_heads
        D = self.head_dim

        T_past = kv_cache.seq_len if kv_cache is not None else 0

        q = self.q_proj(x).view(B, T_new, H, D)
        k = self.k_proj(x).view(B, T_new, H_kv, D)
        v = self.v_proj(x).view(B, T_new, H_kv, D)

        q = self.q_norm(q)
        k = self.k_norm(k)              

        q = torch.transpose(q, 1, 2)
        k = torch.transpose(k, 1, 2)     
        v = torch.transpose(v, 1, 2)
        
        q, k = apply_rope(q, k, cos, sin)

        if kv_cache is not None:
            k, v = kv_cache.update(k,v)

        T_total = T_past + T_new

        k = torch.repeat_interleave(k, self.num_kv_groups, dim=1)
        v = v.repeat_interleave(self.num_kv_groups, dim=1)

        # order of calculating affinities and qk position doesn't matter 
        affinities = q @ k.transpose(-2,-1) * (D ** -0.5)

        query_positions = T_past + torch.arange( # get the positions of new queries 
            T_new,
            device=x.device
        )

        key_positions = torch.arange( # need to query up all keys
            T_total,
            device=x.device
        )
        
        # casual_mask =  key_positions[None, :] <= query_positions[:, None]
        causal_mask = torch.tril(
            torch.ones(
                    T_total,
                    T_total,
                    device=x.device,
                    dtype=torch.bool,
            )
        )[-T_new:]

        masked_affinities = affinities.masked_fill(~causal_mask, float('-inf'))

        wei = F.softmax(masked_affinities, dim=-1)

        out = wei @ v 

        # from B T H D -> transpose 1,2 B H T D -> view B T C
        out = out.transpose(1, 2).contiguous().view(B, T_new, H * D)

        return self.o_proj(out)

        
        

    
        


# ---------------------------------------------------------------------------
# 1e. Decoder layer (pre-norm residual block)  (Drill 05, modernised)
# ---------------------------------------------------------------------------
class DecoderLayer(nn.Module):
    """x = x + self_attn(input_layernorm(x)); x = x + mlp(post_attention_layernorm(x)).

    Names: input_layernorm, self_attn, post_attention_layernorm, mlp.
    """

    def __init__(self, cfg: Qwen3Config):
        super().__init__()

        self.input_layernorm = RMSNorm(cfg.hidden_size,cfg.rms_norm_eps)
        
        self.self_attn = Attention(cfg)
        
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size,cfg.rms_norm_eps)

        self.mlp = MLP(cfg.hidden_size, cfg.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
    ) -> torch.Tensor:

        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache)
        x = x + self.mlp(self.post_attention_layernorm(x))

        return x
# ---------------------------------------------------------------------------
# 1f. The whole model
# ---------------------------------------------------------------------------
class Qwen3Model(nn.Module):
    """Names: embed_tokens (nn.Embedding), layers (nn.ModuleList), norm, rotary_emb."""

    def __init__(self, cfg: Qwen3Config):
        super().__init__()

        self.embed_tokens = nn.Embedding(
            cfg.vocab_size,
            cfg.hidden_size
        )

        self.rotary_emb = RotaryEmbedding(
            cfg.head_dim,
            cfg.rope_theta
        )

        self.layers = nn.ModuleList([
            DecoderLayer(cfg)
            for _ in range(cfg.num_hidden_layers)
        ])

        self.norm = RMSNorm(
            cfg.hidden_size,
            cfg.rms_norm_eps
        )

    def forward(
    self,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor | None = None,
    kv_caches: list[KVCache] | None = None,
    ) -> torch.Tensor:
        """ 
        position_ids defaults to 0..T-1 (Stage 2: offset by the cache length).
        kv_caches: one KVCache per layer, or None for a cache-free forward.
         """
        
        B, T = input_ids.shape

        x = self.embed_tokens(input_ids)

        if position_ids is None: 
            # T is new tokens
            # past_len = # num of tokens processed before
            past_len = kv_caches[0].seq_len if kv_caches is not None else 0
            position_ids = (torch.arange(T, device=input_ids.device) +
            past_len).unsqueeze(0).expand(B, T)
            # from T via torcharrange and past_len -> unsqeeuze [1,T]
            # 1, T -> [B,T]

        cos, sin = self.rotary_emb(position_ids)

        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x = layer(x, cos, sin, kv_cache=layer_cache)

        return self.norm(x)

class Qwen3ForCausalLM(nn.Module):
    """Names: model (Qwen3Model), lm_head (nn.Linear C -> V, no bias)."""

    def __init__(self, cfg: Qwen3Config):
        super().__init__()

        self.model = Qwen3Model(cfg)
        
        self.lm_head = nn.Linear(
            cfg.hidden_size,
            cfg.vocab_size,
            bias=False
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        kv_caches: list[KVCache] | None = None,
    ) -> torch.Tensor:
        """
        input_ids [B, T] -> logits [B, T, V].
        """
        
        x = self.model(input_ids, position_ids, kv_caches)
        
        return self.lm_head(x)




