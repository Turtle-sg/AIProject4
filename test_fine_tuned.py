from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

MODEL_PATH = "fine_tuned_model"

print("Loading fine-tuned tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Loading fine-tuned model...")
model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)

model.eval()

print("\nModel loaded successfully!")

prompt = "Once upon a time"

inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=True,
        temperature=0.8,
        top_k=50,
        repetition_penalty=1.1,
        pad_token_id=tokenizer.eos_token_id
    )

generated_text = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print("\nGenerated text:")
print(generated_text)