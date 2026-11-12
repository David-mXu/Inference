"""Model config for engine v2, read straight from a HuggingFace `config.json`.

Only the fields the forward pass needs are kept. Everything else in the HF config
(rope scaling variants, sliding windows, dropout) is unused by Qwen3-0.6B.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

DEFAULT_MODEL_ID = "Qwen/Qwen3-0.6B"


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden_size: int  # C: width of the residual stream
    intermediate_size: int  # MLP hidden width
    num_hidden_layers: int
    num_attention_heads: int  # query heads (H)
    num_key_value_heads: int  # key/value heads (H_kv); H % H_kv == 0 -> GQA
    head_dim: int  # D: per-head width (NOT always hidden_size // num_heads in Qwen3)
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    eos_token_id: int

    @property
    def num_kv_groups(self) -> int:
        """How many query heads share one KV head."""
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_pretrained(cls, model_id: str = DEFAULT_MODEL_ID) -> "Qwen3Config":
        path = Path(snapshot_download(model_id, allow_patterns=["config.json"]))
        raw = json.loads((path / "config.json").read_text())
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=raw.get("head_dim", raw["hidden_size"] // raw["num_attention_heads"]),
            rms_norm_eps=raw["rms_norm_eps"],
            rope_theta=raw.get("rope_theta", 10000.0),
            tie_word_embeddings=raw.get("tie_word_embeddings", False),
            eos_token_id=raw["eos_token_id"],
        )
