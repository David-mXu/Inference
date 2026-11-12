"""Shared fixtures for the engine-v2 tests.

The HuggingFace Qwen3 model is the reference ("the answer key"): each of your
modules gets the *same* weights and the *same* input as the matching HF module,
and the outputs must agree.

Environment knobs:
  V2_IMPL     module providing the model classes (default: inference.v2.model)
  V2_KV_IMPL  module providing the cache classes (default: inference.v2.kv_cache)
These exist so the harness itself can be checked against a known-good
implementation; normally you never set them.
"""

from __future__ import annotations

import importlib
import os

import pytest
import torch

from _helpers import DEVICE, DTYPE
from inference.v2.config import DEFAULT_MODEL_ID, Qwen3Config


# --- turn unfinished stubs into readable SKIPs ------------------------------
@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    try:
        return (yield)
    except NotImplementedError as e:
        pytest.skip(f"TODO {e}")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_setup(item):
    try:
        return (yield)
    except NotImplementedError as e:
        pytest.skip(f"TODO {e}")


# --- implementations under test ---------------------------------------------
@pytest.fixture(scope="session")
def impl():
    return importlib.import_module(os.environ.get("V2_IMPL", "inference.v2.model"))


@pytest.fixture(scope="session")
def kv_impl():
    return importlib.import_module(os.environ.get("V2_KV_IMPL", "inference.v2.kv_cache"))


# --- reference model ----------------------------------------------------------
@pytest.fixture(scope="session")
def cfg() -> Qwen3Config:
    return Qwen3Config.from_pretrained(DEFAULT_MODEL_ID)


@pytest.fixture(scope="session")
def hf_model():
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        DEFAULT_MODEL_ID, dtype=DTYPE, attn_implementation="sdpa"
    ).to(DEVICE)
    return model.eval()


@pytest.fixture(scope="session")
def my_model(impl):
    """Your full model with real weights. Built once; skips if any piece is a stub."""
    from inference.v2.loader import load_qwen3

    model, _ = load_qwen3(device=DEVICE, dtype=DTYPE, model_cls=impl.Qwen3ForCausalLM)
    return model


@pytest.fixture(scope="session")
def tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(DEFAULT_MODEL_ID)
