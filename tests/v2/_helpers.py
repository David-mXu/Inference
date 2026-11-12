"""Comparison helpers shared by the v2 tests."""

from __future__ import annotations

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float32  # fp32 so mismatches are bugs, not rounding noise


def load_from(dst: torch.nn.Module, src: torch.nn.Module) -> torch.nn.Module:
    """Copy HF module weights into yours (strict: names and shapes must match)."""
    dst.load_state_dict(src.state_dict(), strict=True)
    return dst.to(device=DEVICE, dtype=DTYPE).eval()


def causal_mask(t: int) -> torch.Tensor:
    """Additive [1, 1, T, T] mask for calling HF modules directly."""
    m = torch.full((t, t), float("-inf"), device=DEVICE, dtype=DTYPE).triu(1)
    return m[None, None]


def assert_close(mine: torch.Tensor, ref: torch.Tensor, atol: float, what: str) -> None:
    assert mine.shape == ref.shape, f"{what}: shape {tuple(mine.shape)} != expected {tuple(ref.shape)}"
    err = (mine.float() - ref.float()).abs().max().item()
    assert err <= atol, f"{what}: max |error| = {err:.3e} > {atol:.0e}"
