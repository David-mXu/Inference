"""
Shared batched prefill/decode loop, factored out of benchmark.py so the
load-scaling and accuracy scripts measure the *same* code path.

Everything here is deliberately hand-rolled rather than model.generate():
the point is that batch size, KV cache growth and per-request completion
are all visible, because those are exactly what a real scheduler manages.
"""
import time
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(model_name, dtype="float16"):
    """
    Load model + tokenizer by raw repo id.

    Kept for benchmark.py, which is the standalone teaching script. The sweep
    goes through models.load() instead, which handles quantization backends
    and reports weight memory.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if "awq" in model_name.lower():
        model = AutoModelForCausalLM.from_pretrained(model_name, device_map="cuda")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=getattr(torch, dtype), device_map="cuda"
        )
    model.eval()

    # First CUDA call JIT-compiles Triton kernels (seconds). Burn it here so
    # it never lands inside a timed region.
    with torch.no_grad():
        model(torch.zeros((1, 1), dtype=torch.long, device="cuda"), use_cache=False)
    torch.cuda.synchronize()
    return model, tokenizer


def encode(tokenizer, prompts):
    """Chat-template each prompt into its own (unpadded) id tensor."""
    out = []
    for prompt in prompts:
        enc = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        out.append(enc["input_ids"].to("cuda"))
    return out


def _left_pad(input_ids_list, pad_id):
    """
    Left-pad so every sequence's last real token sits in the final column.
    That is what makes logits[:, -1, :] correct for the whole batch at once,
    and lets the KV cache grow a uniform 1 token/step across requests of
    different prompt lengths.
    """
    max_len = max(ids.shape[1] for ids in input_ids_list)
    input_ids = torch.cat(
        [
            torch.nn.functional.pad(ids, (max_len - ids.shape[1], 0), value=pad_id)
            for ids in input_ids_list
        ],
        dim=0,
    )
    attention_mask = torch.cat(
        [
            torch.nn.functional.pad(torch.ones_like(ids), (max_len - ids.shape[1], 0))
            for ids in input_ids_list
        ],
        dim=0,
    )
    # RoPE positions must skip the padding, or real tokens get shifted.
    position_ids = attention_mask.cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)
    return input_ids, attention_mask, position_ids


@dataclass
class BatchResult:
    """Timings for one batch. Times are seconds, relative to batch start."""

    texts: list = field(default_factory=list)
    ttft: float = 0.0           # prefill latency, shared by the whole batch
    finish_times: list = field(default_factory=list)  # per-request end time
    new_tokens: list = field(default_factory=list)    # per-request token count
    decode_steps: int = 0
    decode_time: float = 0.0    # total time in the decode loop
    peak_mem_gb: float = 0.0


@torch.no_grad()
def run_batch(model, tokenizer, input_ids_list, max_new_tokens=128):
    """
    Prefill the whole batch in one forward pass, then decode step by step
    until every request has emitted EOS (or the token budget runs out).

    Requests that finish early keep being fed through the model — their row
    in the KV cache can't be dropped without slicing every layer's cache.
    That waste is precisely what continuous batching exists to eliminate,
    so we measure it rather than hide it.
    """
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    input_ids, attention_mask, position_ids = _left_pad(input_ids_list, pad_id)
    batch_size = input_ids.shape[0]

    torch.cuda.reset_peak_memory_stats()
    batch_start = time.perf_counter()

    # --- Prefill: one pass over every prompt, fills the KV cache ---
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(
        input_ids,
        attention_mask=attention_mask,
        position_ids=position_ids,
        use_cache=True,
    )
    torch.cuda.synchronize()
    ttft = time.perf_counter() - t0

    past_key_values = out.past_key_values
    cur_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    generated = cur_token

    done = torch.zeros(batch_size, dtype=torch.bool, device="cuda")
    finish_times = [None] * batch_size
    new_tokens = [1] * batch_size

    decode_start = time.perf_counter()
    steps = 0
    for _ in range(max_new_tokens - 1):
        if done.all():
            break
        attention_mask = torch.cat(
            [attention_mask, attention_mask.new_ones((batch_size, 1))], dim=1
        )
        position_ids = position_ids[:, -1:] + 1

        out = model(
            cur_token,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )
        past_key_values = out.past_key_values
        cur_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        generated = torch.cat([generated, cur_token], dim=1)
        steps += 1

        # Record the wall-clock moment each request actually completed, so a
        # short request stuck in a batch with a long one is visible as such.
        newly_done = (cur_token.squeeze(1) == eos_id) & ~done
        if newly_done.any():
            torch.cuda.synchronize()
            now = time.perf_counter() - batch_start
            for i in newly_done.nonzero().flatten().tolist():
                finish_times[i] = now
        for i in range(batch_size):
            if not done[i]:
                new_tokens[i] += 1
        done |= cur_token.squeeze(1) == eos_id

    torch.cuda.synchronize()
    decode_time = time.perf_counter() - decode_start
    batch_end = time.perf_counter() - batch_start
    finish_times = [t if t is not None else batch_end for t in finish_times]

    texts = []
    for row in generated.tolist():
        if eos_id in row:
            row = row[: row.index(eos_id)]
        texts.append(tokenizer.decode(row, skip_special_tokens=True))

    return BatchResult(
        texts=texts,
        ttft=ttft,
        finish_times=finish_times,
        new_tokens=new_tokens,
        decode_steps=steps,
        decode_time=decode_time,
        peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
    )
