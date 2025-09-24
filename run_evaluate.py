# run_evaluation.py

import torch
from datasets import load_dataset
from evaluate import load
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

def main():
    # --- 1. CONFIGURATION ---
    # !!! Make sure this path points to your final checkpoint directory !!!
    model_path = "./t5-small-finetuned-en-to-kn/checkpoint-253287" 
    eval_batch_size = 8  # You can adjust this batch size

    # --- 2. LOAD MODEL AND TOKENIZER ---
    print(f"Loading fine-tuned model from: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
    
    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval() # Set model to evaluation mode

    # --- 3. LOAD AND PREPARE DATASET ---
    print("Preparing validation dataset...")
    raw_datasets = load_dataset("ai4bharat/samanantar", "kn", split="train") # Load only train split
    
    # Create the same validation split as before
    split_datasets = raw_datasets.train_test_split(train_size=0.99, test_size=0.01, seed=42)
    validation_dataset = split_datasets['test']
    
    prefix = "translate English to Kannada: "
    def preprocess_function(examples):
        inputs = [prefix + doc for doc in examples["src"]]
        model_inputs = tokenizer(inputs, max_length=128, truncation=True, padding=True, return_tensors="pt")
        labels = tokenizer(text_target=examples["tgt"], max_length=128, truncation=True, padding=True, return_tensors="pt")
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    # We will process data on the fly, so no need to map the whole dataset
    
    # --- 4. MANUAL EVALUATION LOOP ---
    print("Starting memory-efficient evaluation...")
    metric = load("sacrebleu")
    
    # Iterate through the validation set
    for i in tqdm(range(0, len(validation_dataset), eval_batch_size)):
        batch_examples = validation_dataset[i:i+eval_batch_size]
        
        # Preprocess just one batch at a time
        processed_batch = preprocess_function(batch_examples)
        
        # Move tensors to the correct device
        input_ids = processed_batch['input_ids'].to(device)
        attention_mask = processed_batch['attention_mask'].to(device)
        labels = processed_batch['labels']

        # Don't track gradients to save memory
        with torch.no_grad():
            # Generate predictions
            generated_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=128
            )

        # Decode predictions and labels
        decoded_preds = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        
        # Clean up labels (-100 is for loss calculation, not decoding)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Add the decoded batch to the metric
        metric.add_batch(predictions=decoded_preds, references=[[label] for label in decoded_labels])

    # --- 5. COMPUTE AND PRINT FINAL SCORE ---
    final_score = metric.compute()
    
    print("\n--- Evaluation Finished ---")
    print(f"BLEU Score: {final_score['score']:.4f}")
    print("--------------------------")

if __name__ == "__main__":
    main()