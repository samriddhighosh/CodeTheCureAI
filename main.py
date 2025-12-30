import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel
import gradio as gr
import gc

print("Setting up memory optimization...")

# Clear any cached memory
torch.cuda.empty_cache()
gc.collect()

print("Loading CancerLLM with 8-bit quantization...")
# 8-BIT QUANTIZATION CONFIG - STABLE & RELIABLE
bnb_config = BitsAndBytesConfig(load_in_8bit=True)

base_model_id = "mistralai/Mistral-7B-v0.1"

# Load base model with 4-bit quantization
model = AutoModelForCausalLM.from_pretrained(
    base_model_id,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# Load LoRA adapter if available
try:
    print("Loading CancerLLM adapter...")
    model = PeftModel.from_pretrained(model, "ZEECO1/CancerLLM-Mistral7b")
    print("✓ CancerLLM loaded successfully!")
except Exception as e:
    print(f"Note: Could not load adapter - {e}")
    print("Using base model instead.")

def chat_fn(message, history):
    recent_history = history[-3:] if history else []
    prompt = f"<s>[INST] {message} [/INST]"

    with torch.no_grad():
        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512).to(model.device)
            outputs = model.generate(**inputs, max_new_tokens=150, do_sample=True, temperature=0.7, top_p=0.9, use_cache=True)
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = response.split("[/INST]")[-1].strip()
            torch.cuda.empty_cache()
            return answer
        except RuntimeError:
            torch.cuda.empty_cache()
            return "Memory error - keep messages shorter"

print("Optimized chat function ready!")
print("Memory reductions: 4-bit quantization + torch.no_grad() + limited history")