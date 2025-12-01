from transformers import AutoTokenizer,AutoModelForCausalLM
import os

os.makedirs("./qwen2.5-0.5b", exist_ok=True)

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
model.save_pretrained("./qwen2.5-0.5b", safe_serialization=False)

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B", trust_remote_code=True)
tokenizer.save_pretrained("./qwen2.5-0.5b")
