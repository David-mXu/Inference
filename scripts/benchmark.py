"""
Phase 1: measure prefill vs. decode separately instead of trusting a single
tokens/sec average — prefill is one forward pass over the whole prompt
(compute-bound), decode is one token at a time reusing the KV cache
(memory-bandwidth-bound). We call model() directly instead of
model.generate() so both phases are visible.
"""
import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--prompt", default="Explain what a KV cache is in one paragraph.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()

    args.prompt = [
    "Explain KV cache in one paragraph.",
    "What is quantization?",
    "How do transformers work?"
    ]

    dtype = getattr(torch, args.dtype)

    print(f"Loading {args.model} in {args.dtype}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    
    # Check if model is AWQ (quantized)
    if "awq" in args.model.lower():
        print("Detected AWQ model, loading without torch_dtype...")
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map="cuda")
    else:
        print(f"Loading with torch_dtype={args.dtype}...")
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="cuda")

    model.eval()

    n_params = sum(p.numel() for p in model.parameters())

    # Warm-up: the first CUDA call triggers Triton kernel JIT-compilation
    # (seconds), which would otherwise swamp the timed prefill below.
    with torch.no_grad():
        model(torch.zeros((1, 1), dtype=torch.long, device="cuda"), use_cache=False)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    weight_mem_gb = torch.cuda.memory_allocated() / 1e9 # 1e9 turns bytes to GB

    messages_list = [[{"role": "user", "content": prompt}]
                        for prompt in args.prompt 
                    ]
    input_ids_list = [] 
    for messages in messages_list:
        inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
        input_ids_list.append(inputs["input_ids"])


    # Left-pad (not right-pad) so every sequence's last real token lands in
    # the same final column. That's what makes `logits[:, -1, :]` valid for
    # the whole batch at once, and what lets the KV cache grow by a uniform
    # 1 token/step across requests of different prompt length. Right-padding
    # would need a different attention position per row at every decode
    # step (extra bookkeeping generate() normally hides from you).
    pad_id = tokenizer.pad_token_id
    max_len = max(ids.shape[1] for ids in input_ids_list)
    input_ids_batch = torch.cat([
        torch.nn.functional.pad(ids, (max_len - ids.shape[1], 0), value=pad_id)
        for ids in input_ids_list
    ], dim=0)
    attention_mask = torch.cat([
        torch.nn.functional.pad(torch.ones_like(ids), (max_len - ids.shape[1], 0))
        for ids in input_ids_list
    ], dim=0)

    # Position ids must skip the left padding, otherwise RoPE would think
    # the padding tokens are part of the sequence and shift real positions.
    position_ids = attention_mask.cumsum(-1) - 1
    position_ids.masked_fill_(attention_mask == 0, 1)

    prompt_len = input_ids_batch.shape[1]

    # --- Prefill: one forward pass over the whole prompt ---
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(
            input_ids_batch,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
        )
    torch.cuda.synchronize()
    prefill_time = time.perf_counter() - t0

    past_key_values = out.past_key_values

    # cur_token/generated carry all 3 sequences through decode - the KV
    # cache's batch dim is fixed at 3 from prefill, so every subsequent
    # forward pass must feed all 3 (you can't slice down to "just request 0"
    # without also slicing the cache for every layer).
    cur_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)  # [3, 1]
    generated = cur_token  # grows to [3, T]

    decode_times = []
    for _ in range(args.max_new_tokens - 1):
        attention_mask = torch.cat(
            [attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=1
        )
        position_ids = position_ids[:, -1:] + 1

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(
                cur_token,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
        torch.cuda.synchronize()
        decode_times.append(time.perf_counter() - t0)

        past_key_values = out.past_key_values
        cur_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        generated = torch.cat([generated, cur_token], dim=1)
        # Stop once request 0 (the one we time) hits EOS; the other rows'
        # text is still truncated at their own EOS below before printing.
        if cur_token[0].item() == tokenizer.eos_token_id:
            break

    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9
    avg_decode = sum(decode_times) / len(decode_times)

    texts = []
    for row in generated.tolist():
        if tokenizer.eos_token_id in row:
            row = row[: row.index(tokenizer.eos_token_id)]
        texts.append(tokenizer.decode(row, skip_special_tokens=True))

    print("\n--- Results ---")
    print(f"Params:                {n_params / 1e9:.2f}B")
    print(f"Weights VRAM:          {weight_mem_gb:.2f} GB")
    print(f"Peak VRAM (+KV cache): {peak_mem_gb:.2f} GB")
    print(f"Prompt tokens:         {prompt_len}")
    print(f"Time to first token:   {prefill_time * 1000:.1f} ms  (prefill, compute-bound)")
    print(f"Inter-token latency:   {avg_decode * 1000:.2f} ms/token  (decode, bandwidth-bound)")
    print(f"Decode throughput:     {1 / avg_decode:.1f} tok/s")

    for prompt, text in zip(args.prompt, texts):
        print(f"\n[{prompt}]\n{text}")


if __name__ == "__main__":
    main()
