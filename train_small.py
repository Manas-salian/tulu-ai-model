# train.py

import torch
from datasets import load_dataset
from evaluate import load
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import numpy as np

def main():
    model_checkpoint = "t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint)
    metric = load("sacrebleu")
    # 1. LOAD DATASET AND METRIC
    print("Loading dataset...")
    raw_datasets = load_dataset("ai4bharat/samanantar", "kn", split="train")

    # --- 2. CREATE A SMALLER SUBSET FOR FASTER TRAINING ---
    # Shuffle the dataset and select a smaller portion
    # 200,000 for training, 2,000 for validation. You can adjust these numbers.
    shuffled_dataset = raw_datasets.shuffle(seed=42)
    train_subset = shuffled_dataset.select(range(50000))
    validation_subset = shuffled_dataset.select(range(50000, 50500))
    print(f"Using a subset of {len(train_subset)} for training and {len(validation_subset)} for validation.")


    # THIS IS THE CORRECTED VERSION
    def preprocess_function(examples):
        prefix = "translate English to Kannada: "  # <-- Move the definition INSIDE
        inputs = [prefix + doc for doc in examples["src"]]
        targets = [doc for doc in examples["tgt"]]
        model_inputs = tokenizer(inputs, max_length=128, truncation=True)
        labels = tokenizer(text_target=targets, max_length=128, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs


    # --- 3. TOKENIZE THE SUBSET ---
    # (The preprocess_function remains the same as before)
    print("Tokenizing the subset...")
    tokenized_train_dataset = train_subset.map(preprocess_function, batched=True)
    tokenized_validation_dataset = validation_subset.map(preprocess_function, batched=True)


    # 3. PREPROCESSING
    prefix = "translate English to Kannada: "
    max_input_length = 128
    max_target_length = 128


    # 4. TRAINING ARGUMENTS
    batch_size = 16 # Adjust this based on your GPU's VRAM
    model_name = model_checkpoint.split("/")[-1]
    
    args = Seq2SeqTrainingArguments(
        f"{model_name}-finetuned-en-to-kn-small",
        eval_strategy="no",              # <-- CHANGE THIS to "no"
        max_steps=12500,                 # Keep your desired total steps
        logging_steps=1000,              # Keep logging to see progress
        save_steps=2500,               # <-- IMPORTANT: Keep saving checkpoints
        learning_rate=2e-5,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,    # This is no longer used but can be left
        weight_decay=0.01,
        save_total_limit=5,              # Increased limit to save all checkpoints
        predict_with_generate=True,
        fp16=True,
        push_to_hub=False,
    # eval_steps is no longer needed since eval_strategy is "no"
    )
    
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    # In your train.py script

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred

        # FIX: Clean up predictions just like you do for labels
        predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    
        # Replace -100 in the labels as we can't decode them.
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Sacrebleu expects a list of predictions and a list of lists of references
        decoded_labels = [[label] for label in decoded_labels]

        result = metric.compute(predictions=decoded_preds, references=decoded_labels)
        result = {"bleu": result["score"]}

        prediction_lens = [np.count_nonzero(pred != tokenizer.pad_token_id) for pred in predictions]
        result["gen_len"] = np.mean(prediction_lens)
    
        return {k: round(v, 4) for k, v in result.items()}

    # 5. TRAINER
    trainer = Seq2SeqTrainer(
        model,
        args,
        train_dataset=tokenized_train_dataset,      # Use the new tokenized subset
        eval_dataset=tokenized_validation_dataset,  # Use the new tokenized subset
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    # 6. START TRAINING
    print("Starting training...")
    trainer.train()
    
    # Optionally, push to hub after training is complete
    # trainer.push_to_hub()
    print("Training finished!")

    print("Resuming training from the last checkpoint...")
    trainer.train(resume_from_checkpoint=True)

if __name__ == "__main__":
    main()