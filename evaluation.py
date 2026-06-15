# evaluation.py
import os
import logging
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Suppress console logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
logging.getLogger("transformers").setLevel(logging.ERROR)

def main():
    model_path = 'gpt_model'
    tokenizer_path = 'gpt_tokenizer'

    if not os.path.exists(model_path) or not os.path.exists(tokenizer_path):
        print("Error: Saved model folders not found. Please run model_training.py first.")
        return

    print("Loading local standard GPT model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.eval()

    # Evaluation validation set
    test_prompts = [
        "The future of space exploration depends on",
        "Deep inside the ancient temple, the explorers discovered a"
    ]
    
    print("\nEvaluating text generation capabilities...")
    for prompt in test_prompts:
        print(f"\nPrompt: '{prompt}'")
        inputs = tokenizer(prompt, return_tensors="pt")
        
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_length=40, 
                num_return_sequences=1, 
                pad_token_id=50256,
                do_sample=True,
                temperature=0.8
            )
        generation_time = time.time() - start_time
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"Generated Text: \"{generated_text}\"")
        print(f"Generation Latency: {generation_time:.4f} seconds")

if __name__ == '__main__':
    main()