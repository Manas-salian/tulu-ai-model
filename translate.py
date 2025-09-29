import torch
from transformers import AutoTokenizer,AutoModelForSeq2SeqLM
import sys

def translate_sentence(sentence: str, model, tokenizer, device):
    """Translates a single English sentence to Kannada."""
    
    # 1. Prepare the input with the required prefix
    prefix = "translate English to Kannada: "
    input_text = prefix + sentence
    
    # 2. Tokenize the text
    # The '.to(device)' moves the tensors to the GPU
    inputs = tokenizer(input_text, return_tensors="pt").to(device)

    # 3. Generate the translation
    # No need to track gradients for inference
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=128  # Set max length for the output
        )

    # 4. Decode the generated tokens back to a string
    decoded_preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    
    return decoded_preds[0]

def main():
    # --- CONFIGURATION ---
    # Make sure this path points to your final checkpoint directory
    model_path = "./t5-small-finetuned-en-to-kn-small/checkpoint-12500"
    
    # --- LOAD MODEL AND TOKENIZER ---
    print(f"Loading model from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    
    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval() # Set model to evaluation mode
    print("Model loaded successfully.")

    # --- GET INPUT TEXT ---
    # Check if a sentence was provided as a command-line argument
    if len(sys.argv) > 1:
        # Join all arguments to form the sentence
        input_sentence = " ".join(sys.argv[1:])
    else:
        # Use a default sentence if none is provided
        print("\nNo sentence provided. Using a default example.")
        print("To translate your own sentence, run: python translate.py 'Your sentence here'")
        input_sentence = "The weather in India is very nice today."

    # --- TRANSLATE ---
    print(f"\nInput: {input_sentence}")
    translation = translate_sentence(input_sentence, model, tokenizer, device)
    
    print("-" * 20)
    print(f"Translation: {translation}")
    print("-" * 20)

if __name__ == "__main__":
    main()