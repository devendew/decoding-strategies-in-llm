import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, AutoModelForCausalLM

# Load model and tokenizer
model_name = "meta-llama/Llama-3.1-8B"  # Example model, change as needed
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# Set pad token for LLaMA (it doesn't have one by default)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.eos_token_id

# Input prompt
prompt = "Write about APJ Abdul Kalam in 150 words."
inputs = tokenizer(prompt, return_tensors="pt").to(device)

MAX_LENGTH = 200  # Maximum length of the generated text

# ===============================
# 1. Greedy Decoding
# ===============================
greedy_output = model.generate(
    **inputs,
    max_length=MAX_LENGTH,
    do_sample=False
)
print("="*80)
print("Greedy:\n", tokenizer.decode(greedy_output[0], skip_special_tokens=True))

# ===============================
# 2. Beam Search
# ===============================
beam_output = model.generate(
    **inputs,
    max_length=MAX_LENGTH,
    num_beams=5,
    early_stopping=True
)
print("="*80)
print("\nBeam Search:\n", tokenizer.decode(beam_output[0], skip_special_tokens=True))

# ===============================
# 3. Nucleus Sampling (Top-p)
# ===============================
nucleus_output = model.generate(
    **inputs,
    max_length=MAX_LENGTH,
    do_sample=True,
    top_p=0.9,
    # top_k=0
)
print("="*80)
print("\nNucleus Sampling:\n", tokenizer.decode(nucleus_output[0], skip_special_tokens=True))

# ===============================
# 4. Contrastive Search
# ===============================
# HuggingFace supports contrastive search in newer versions
print("="*80)
print("\nContrastive Search:")
try:
    contrastive_output = model.generate(
        input_ids=inputs['input_ids'],
        attention_mask=inputs.get('attention_mask', None),
        max_length=MAX_LENGTH,
        penalty_alpha=0.6,    # contrastive coefficient
        # top_k=4,              # candidate tokens
        pad_token_id=tokenizer.pad_token_id
    )
    print(tokenizer.decode(contrastive_output[0], skip_special_tokens=True))
except Exception as e:
    print(f"Error with contrastive search: {type(e).__name__}")
    print(f"Details: {str(e)}")
    print("\nTrying alternative implementation...")
    
    # Fallback: Use a different approach or skip
    print("Contrastive search may not be fully supported for this model/version.")
    print("The other three methods (Greedy, Beam Search, Nucleus Sampling) worked successfully.")
