import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import GPT2LMHeadModel, GPT2Tokenizer


device = "cuda" if torch.cuda.is_available() else "cpu"

# Load model and tokenizer
model_name = "gpt2"
model = GPT2LMHeadModel.from_pretrained('gpt2').to(device)
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')

# Set pad token for GPT-2
tokenizer.pad_token = tokenizer.eos_token

# Input prompt
prompt = "Write a short story about a robot learning emotions."
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# ===============================
# 1. Greedy Decoding
# ===============================
greedy_output = model.generate(
    **inputs,
    max_length=50,
    do_sample=False
)
print("Greedy:\n", tokenizer.decode(greedy_output[0], skip_special_tokens=True))

# ===============================
# 2. Beam Search
# ===============================
beam_output = model.generate(
    **inputs,
    max_length=50,
    num_beams=5,
    early_stopping=True
)
print("\nBeam Search:\n", tokenizer.decode(beam_output[0], skip_special_tokens=True))

# ===============================
# 3. Nucleus Sampling (Top-p)
# ===============================
nucleus_output = model.generate(
    **inputs,
    max_length=50,
    do_sample=True,
    top_p=0.9,
    top_k=0
)
print("\nNucleus Sampling:\n", tokenizer.decode(nucleus_output[0], skip_special_tokens=True))

# ===============================
# 4. Contrastive Search
# ===============================
# HuggingFace supports contrastive search in newer versions (transformers >= 4.19)
print("\nContrastive Search:")
try:
    contrastive_output = model.generate(
        input_ids=inputs['input_ids'],
        attention_mask=inputs.get('attention_mask', None),
        max_length=50,
        penalty_alpha=0.6,    # contrastive coefficient
        top_k=4,              # candidate tokens
        pad_token_id=tokenizer.eos_token_id
    )
    print(tokenizer.decode(contrastive_output[0], skip_special_tokens=True))
except AttributeError as e:
    print(f"Contrastive search not supported for this model.")
    print(f"Error: {str(e)[:100]}")
    print("Note: Contrastive search requires transformers >= 4.24.0 and specific model support")
except Exception as e:
    print(f"Error running contrastive search: {type(e).__name__}")
    print(f"Details: {str(e)[:150]}")
