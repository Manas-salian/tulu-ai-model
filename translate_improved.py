import torch
import os
import sys
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def find_latest_checkpoint(base_dir):
    """Find the latest checkpoint in the model directory."""
    if not os.path.exists(base_dir):
        return None
    
    # Look for checkpoint directories
    checkpoints = []
    for item in os.listdir(base_dir):
        if item.startswith("checkpoint-"):
            checkpoint_path = os.path.join(base_dir, item)
            if os.path.isdir(checkpoint_path):
                # Extract step number
                try:
                    step_num = int(item.split("-")[1])
                    checkpoints.append((step_num, checkpoint_path))
                except:
                    continue
    
    if checkpoints:
        # Return the checkpoint with the highest step number
        return max(checkpoints, key=lambda x: x[0])[1]
    
    # If no checkpoints found, check if the base directory contains model files
    model_files = ["config.json", "pytorch_model.bin", "tokenizer.json"]
    if all(os.path.exists(os.path.join(base_dir, f)) for f in ["config.json"]):
        return base_dir
    
    return None

def translate_sentence(sentence: str, model, tokenizer, device):
    """Translates a single English sentence to Kannada."""
    
    # 1. Prepare the input with the required prefix
    prefix = "translate English to Kannada: "
    input_text = prefix + sentence
    
    print(f"Input text with prefix: {input_text}")
    
    # 2. Tokenize the text
    inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    print(f"Tokenized input shape: {inputs['input_ids'].shape}")

    # 3. Generate the translation
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=128,
            num_beams=4,  # Use beam search for better quality
            early_stopping=True,
            do_sample=False,
        )
    
    print(f"Generated ids shape: {generated_ids.shape}")
    print(f"Generated ids: {generated_ids[0].tolist()}")

    # 4. Decode the generated tokens back to a string
    decoded_preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    
    return decoded_preds[0]

def main():
    # --- CONFIGURATION ---
    # Try multiple possible model paths
    possible_paths = [
        "./t5-small-finetuned-en-to-kn-optimized",
        "./t5-small-finetuned-en-to-kn-improved",
        "./t5-small-finetuned-en-to-kn-small",
        "./t5-small-finetuned-en-to-kn",
    ]
    
    model_path = None
    for path in possible_paths:
        if os.path.exists(path):
            # Try to find the latest checkpoint
            latest_checkpoint = find_latest_checkpoint(path)
            if latest_checkpoint:
                model_path = latest_checkpoint
                break
    
    if not model_path:
        print("ERROR: No trained model found!")
        print("Please train the model first using:")
        print("python train_improved.py")
        print("\nSearched for models in:")
        for path in possible_paths:
            print(f"  - {path}")
        return
    
    # --- LOAD MODEL AND TOKENIZER ---
    print(f"Loading model from: {model_path}")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        print("✓ Model and tokenizer loaded successfully")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model.to(device)
    model.eval()

    # --- GET INPUT TEXT ---
    if len(sys.argv) > 1:
        input_sentence = " ".join(sys.argv[1:])
    else:
        print("\nNo sentence provided. Using a default example.")
        print("To translate your own sentence, run:")
        print("python translate_improved.py 'Your sentence here'")
        print()
        input_sentence = "The weather in India is very nice today."

    # --- TRANSLATE ---
    print(f"\nInput: {input_sentence}")
    print("Translating...")
    print("-" * 50)
    
    try:
        translation = translate_sentence(input_sentence, model, tokenizer, device)
        print(f"Translation: {translation}")
    except Exception as e:
        print(f"Error during translation: {e}")
        import traceback
        traceback.print_exc()
    
    print("-" * 50)

    # Interactive mode
    print("\nEntering interactive mode. Type 'quit' to exit.")
    while True:
        try:
            user_input = input("\nEnter English text to translate: ").strip()
            if user_input.lower() in ['quit', 'exit', 'q']:
                break
            if user_input:
                translation = translate_sentence(user_input, model, tokenizer, device)
                print(f"Translation: {translation}")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
