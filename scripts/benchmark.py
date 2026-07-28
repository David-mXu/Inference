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


    # Pad all to the same length and stack into a batch
    max_len = max(ids.shape[1] for ids in input_ids_list)
    input_ids_batch = torch.cat([
        torch.nn.functional.pad(ids, (0, max_len - ids.shape[1]))
        for ids in input_ids_list
    ], dim=0)
     
    prompt_len = input_ids_batch.shape[1]

    # --- Prefill: one forward pass over the whole prompt ---
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids_batch, use_cache=True) # out results in a logit and k/v
    torch.cuda.synchronize()
    prefill_time = time.perf_counter() - t0

    past_key_values = out.past_key_values # save KV cache
    cur_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True) # stores next token ID
    generated = [cur_token.item()]  # adds token ID to list (to eventually spit out)

    # --- Decode: one token at a time, reusing the KV cache ---
    decode_times = []
    for _ in range(args.max_new_tokens - 1):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(cur_token, past_key_values=past_key_values, use_cache=True)
        torch.cuda.synchronize()
        decode_times.append(time.perf_counter() - t0)

        past_key_values = out.past_key_values
        cur_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        generated.append(cur_token.item())
        if cur_token.item() == tokenizer.eos_token_id:
            break

    peak_mem_gb = torch.cuda.max_memory_allocated() / 1e9 
    text = tokenizer.decode(generated, skip_special_tokens=True)
    avg_decode = sum(decode_times) / len(decode_times)

    print("\n--- Results ---")
    print(f"Params:                {n_params / 1e9:.2f}B")
    print(f"Weights VRAM:          {weight_mem_gb:.2f} GB")
    print(f"Peak VRAM (+KV cache): {peak_mem_gb:.2f} GB")
    print(f"Prompt tokens:         {prompt_len}")
    print(f"Time to first token:   {prefill_time * 1000:.1f} ms  (prefill, compute-bound)")
    print(f"Inter-token latency:   {avg_decode * 1000:.2f} ms/token  (decode, bandwidth-bound)")
    print(f"Decode throughput:     {1 / avg_decode:.1f} tok/s")
    print(f"\nGenerated {len(generated)} tokens:\n{text}")


if __name__ == "__main__":
    main()
