# model_training.py
import os
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM

# Mute system and library logging warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'
logging.getLogger("transformers").setLevel(logging.ERROR)

def main():
    model_name = "gpt2"
    print(f"Downloading standard GPT model: {model_name}...")
    
    # Fetch model and tokenizer from Hugging Face hub
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # Build target directory structures
    os.makedirs("gpt_model", exist_ok=True)
    os.makedirs("gpt_tokenizer", exist_ok=True)
    
    # Save objects locally
    model.save_pretrained("gpt_model")
    tokenizer.save_pretrained("gpt_tokenizer")
    print("\nGPT Model and Tokenizer successfully saved locally to 'gpt_model/' and 'gpt_tokenizer/'.")

if __name__ == '__main__':
    main()