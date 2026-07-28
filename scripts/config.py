from transformers import AutoConfig
config = AutoConfig.from_pretrained("Qwen/Qwen3-8B-AWQ")
print(config)