"""
Workloads: what we send at the model, and how we grade it.

A workload is just a list of prompts plus (optionally) gold answers. When
gold answers exist the sweep reports accuracy, which lets a single run answer
both "how fast" and "how correct" for the same configuration.
"""
import re
from dataclasses import dataclass, field

from datasets import load_dataset

CHAT_PROMPTS = [
    "Explain what a KV cache is in one paragraph.",
    "What is quantization in machine learning?",
    "How do transformers work?",
    "Write a haiku about GPUs.",
    "Why is decoding memory-bandwidth bound?",
    "What does TTFT stand for and why does it matter?",
    "Name three ways to reduce VRAM usage during inference.",
    "What is continuous batching?",
]

# Nudges the model toward a parseable ending. Without it small models ramble
# past the token budget and the grader finds nothing — which would look like
# an accuracy loss that is really a parsing failure.
GSM8K_INSTRUCTION = (
    "Solve the problem step by step. "
    "End your response with the final numeric answer on its own line "
    "in the form '#### <number>'.\n\nProblem: "
)

_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


@dataclass
class Workload:
    name: str
    prompts: list
    golds: list = field(default_factory=list)  # empty => speed-only workload

    @property
    def graded(self):
        return bool(self.golds)


def _to_float(s):
    s = s.replace(",", "").rstrip(".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_answer(text):
    """Prefer the number after '####'; fall back to the last number seen."""
    if "####" in text:
        match = _NUMBER.search(text.rsplit("####", 1)[1])
        if match:
            return _to_float(match.group())
    matches = _NUMBER.findall(text)
    return _to_float(matches[-1]) if matches else None


def grade(texts, golds):
    """Returns (n_correct, n_unparseable). Compared numerically so 42 == 42.0."""
    correct = unparseable = 0
    for text, gold in zip(texts, golds):
        pred = extract_answer(text)
        if pred is None:
            unparseable += 1
        elif pred == gold:
            correct += 1
    return correct, unparseable


def build(name, n=None, repeat=1):
    """
    name: "chat" (speed only) or "gsm8k" (graded).
    repeat: tile the prompt list, for driving load past what one pass gives.
    """
    if name == "chat":
        prompts = CHAT_PROMPTS * repeat
        return Workload("chat", prompts[:n] if n else prompts)

    if name == "gsm8k":
        # Must be namespaced — the bare "gsm8k" alias is rejected by datasets>=5.
        ds = load_dataset("openai/gsm8k", "main", split="test")
        ds = ds.select(range(min(n or 100, len(ds))))
        prompts = [GSM8K_INSTRUCTION + q for q in ds["question"]]
        # Gold answers always end in '#### <number>'.
        golds = [_to_float(a.rsplit("####", 1)[1].strip()) for a in ds["answer"]]
        return Workload("gsm8k", prompts, golds)

    raise ValueError(f"unknown workload {name!r} (expected 'chat' or 'gsm8k')")
