# ===============================================================
# Beam Search Example with LLaMA 3 (Meta-Llama-3-8B-Instruct)
# ===============================================================

from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# ---------------------------------------------------------------
# 1. Load the LLaMA-3 model and tokenizer
# ---------------------------------------------------------------
model_name = "meta-llama/Meta-Llama-3-8B-Instruct"

# If GPU memory is limited, you can use a smaller one like:
# model_name = "meta-llama/Llama-3-8B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16,  # use half precision for speed
    device_map="auto"           # automatically use available GPU(s)
)

# ---------------------------------------------------------------
# 2. Define prompt
# ---------------------------------------------------------------
prompt = (
    "Explain machine learning in simple terms. "
    "Then give two examples of where it is used."
)

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

# ---------------------------------------------------------------
# 3. Generate text using different decoding strategies
# ---------------------------------------------------------------

# Greedy decoding (beam width = 1)
greedy_output = model.generate(
    **inputs,
    max_new_tokens=60,
    num_beams=1,
    early_stopping=True
)
print("\n=== Greedy Decoding ===")
print(tokenizer.decode(greedy_output[0], skip_special_tokens=True))

# Beam Search with 3 beams
beam3_output = model.generate(
    **inputs,
    max_new_tokens=60,
    num_beams=3,
    early_stopping=True
)
print("\n=== Beam Search (num_beams=3) ===")
print(tokenizer.decode(beam3_output[0], skip_special_tokens=True))

# Beam Search with 5 beams
beam5_output = model.generate(
    **inputs,
    max_new_tokens=60,
    num_beams=5,
    early_stopping=True
)
print("\n=== Beam Search (num_beams=5) ===")
print(tokenizer.decode(beam5_output[0], skip_special_tokens=True))

# Beam Search with length normalization
beam5_norm_output = model.generate(
    **inputs,
    max_new_tokens=60,
    num_beams=5,
    early_stopping=True,
    length_penalty=0.8
)
print("\n=== Beam Search (num_beams=5, length_penalty=0.8) ===")
print(tokenizer.decode(beam5_norm_output[0], skip_special_tokens=True))

# ---------------------------------------------------------------
# 4. Compare all results
# ---------------------------------------------------------------
print("\n\nSummary of Results:")
print("- Greedy:",
      tokenizer.decode(greedy_output[0], skip_special_tokens=True))
print("- Beam(3):",
      tokenizer.decode(beam3_output[0], skip_special_tokens=True))
print("- Beam(5):",
      tokenizer.decode(beam5_output[0], skip_special_tokens=True))
print("- Beam(5, length_penalty=0.8):",
      tokenizer.decode(beam5_norm_output[0], skip_special_tokens=True))
