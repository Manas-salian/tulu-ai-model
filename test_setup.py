import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def test_setup():
    """Test the training setup with a small sample."""
    print("Testing training setup...")
    
    # Test model and tokenizer loading
    print("1. Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
    print("✓ Model and tokenizer loaded")
    
    # Test dataset loading
    print("2. Loading dataset...")
    raw_datasets = load_dataset("ai4bharat/samanantar", "kn", split="train")
    sample = raw_datasets.select(range(5))
    print("✓ Dataset loaded")
    print(f"Dataset size: {len(raw_datasets)}")
    
    # Test preprocessing
    print("3. Testing preprocessing...")
    prefix = "translate English to Kannada: "
    
    def preprocess_function(examples):
        inputs = [prefix + doc for doc in examples["src"]]
        targets = [doc for doc in examples["tgt"]]
        model_inputs = tokenizer(inputs, max_length=128, truncation=True)
        labels = tokenizer(text_target=targets, max_length=128, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs
    
    tokenized_sample = sample.map(preprocess_function, batched=True)
    print("✓ Preprocessing works")
    
    # Test a sample translation
    print("4. Testing sample translation...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    
    sample_english = raw_datasets[0]["src"]
    sample_kannada = raw_datasets[0]["tgt"]
    
    input_text = prefix + sample_english
    inputs = tokenizer(input_text, return_tensors="pt").to(device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=128
        )
    
    decoded_pred = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    print(f"\nSample data:")
    print(f"English: {sample_english}")
    print(f"Expected Kannada: {sample_kannada}")
    print(f"Generated (untrained): {decoded_pred}")
    
    print("\n✓ All tests passed! Ready to train.")
    
    # Check GPU availability
    if torch.cuda.is_available():
        print(f"GPU available: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("No GPU available, will use CPU (training will be slower)")

if __name__ == "__main__":
    test_setup()
