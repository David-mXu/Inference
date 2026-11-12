"""Load real Qwen3 safetensors weights into the hand-written v2 model.

`strict=True` is deliberate: if a module name or shape in model.py doesn't match
the checkpoint, loading fails with a list of missing/unexpected keys instead of
silently leaving random weights in place.
"""

from __future__ import annotations

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

from inference.v2.config import DEFAULT_MODEL_ID, Qwen3Config


def load_qwen3(
    model_id: str = DEFAULT_MODEL_ID,
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    model_cls: type | None = None,
):
    """Build `model_cls(cfg)` on `device` and fill it with checkpoint weights.

    Returns (model, cfg). model_cls defaults to inference.v2.model.Qwen3ForCausalLM;
    the tests pass a different class when self-testing the harness.
    """
    if model_cls is None:
        from inference.v2.model import Qwen3ForCausalLM as model_cls

    cfg = Qwen3Config.from_pretrained(model_id)
    path = Path(snapshot_download(model_id, allow_patterns=["*.safetensors", "*.json"]))

    # Read to CPU first: load_state_dict copies into the GPU params, so we never
    # hold the checkpoint AND the model on an 8 GB card at the same time.
    state: dict[str, torch.Tensor] = {}
    for shard in sorted(path.glob("*.safetensors")):
        state.update(load_file(str(shard), device="cpu"))

    if cfg.tie_word_embeddings and "lm_head.weight" not in state:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]

    with torch.device(device):
        model = model_cls(cfg)
    model.load_state_dict(state, strict=True)
    if cfg.tie_word_embeddings:
        # Share one tensor instead of holding two 155M-param copies (~600 MB in fp32).
        model.lm_head.weight = model.model.embed_tokens.weight
    return model.to(dtype).eval(), cfg
