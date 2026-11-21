import torch
from inference.engine import load, encode, run_batch

print("Loading model and tokenizer...")
model, tokenizer = load("Qwen/Qwen2.5-1.5B-Instruct")

input_ids_list = encode(tokenizer, ["Hello, how are you?", "What is the capital of France?"])

print("Profiling prefill + decode...")

