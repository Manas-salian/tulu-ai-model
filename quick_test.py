import os
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def quick_test():
    """Quickly test the latest checkpoint with a simple translation."""
    
    # Find the latest checkpoint
    model_dir = "t5-small-finetuned-en-to-kn-improved"
    if not os.path.exists(model_dir):
        print("❌ No model directory found. Training might still be in progress.")
        return
    
    checkpoints = []
    for item in os.listdir(model_dir):
        if item.startswith("checkpoint-"):
            try:
                step_num = int(item.split("-")[1])
                checkpoint_path = os.path.join(model_dir, item)
                if os.path.isdir(checkpoint_path):
                    checkpoints.append((step_num, checkpoint_path))
            except:
                continue
    
    if not checkpoints:
        print("❌ No checkpoints found. Training might still be in progress.")
        return
    
    # Get the latest checkpoint
    latest_step, latest_path = max(checkpoints, key=lambda x: x[0])
    print(f"🔍 Testing checkpoint at step {latest_step}")
    print(f"📁 Path: {latest_path}")
    
    # Load model and tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(latest_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(latest_path)
        print("✅ Model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    # Test sentences
    test_sentences = [
        "Hello, how are you?",
        "The weather is nice today.",
        "I love programming.",
        "This is a simple test.",
        "Good morning!"
    ]
    
    prefix = "translate English to Kannada: "
    
    print("\n🧪 Translation Tests:")
    print("=" * 50)
    
    for sentence in test_sentences:
        input_text = prefix + sentence
        inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=128)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=128,
                num_beams=4,
                early_stopping=True,
                do_sample=False,
            )
        
        translation = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        print(f"English: {sentence}")
        print(f"Kannada: {translation}")
        print("-" * 30)
    
    print("✅ Quick test completed!")

if __name__ == "__main__":
    quick_test()
