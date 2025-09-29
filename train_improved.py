# train_improved.py

import torch
import os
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
    # 1. CONFIGURATION
    model_checkpoint = "t5-small"
    output_dir = "t5-small-finetuned-en-to-kn-improved"
    
    # Load tokenizer and model
    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint)
    
    # Load metric
    metric = load("sacrebleu")
    
    # 2. LOAD AND PREPARE DATASET
    print("Loading dataset...")
    raw_datasets = load_dataset("ai4bharat/samanantar", "kn", split="train")
    
    # Use a manageable subset for training
    print("Creating train/validation split...")
    shuffled_dataset = raw_datasets.shuffle(seed=42)
    
    # Use more data but still manageable
    train_size = 100000  # 100K examples for training
    val_size = 5000     # 5K examples for validation
    
    train_dataset = shuffled_dataset.select(range(train_size))
    validation_dataset = shuffled_dataset.select(range(train_size, train_size + val_size))
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(validation_dataset)}")
    
    # 3. PREPROCESSING
    prefix = "translate English to Kannada: "
    max_input_length = 128
    max_target_length = 128

    def preprocess_function(examples):
        inputs = [prefix + doc for doc in examples["src"]]
        targets = [doc for doc in examples["tgt"]]
        model_inputs = tokenizer(inputs, max_length=max_input_length, truncation=True)
        labels = tokenizer(text_target=targets, max_length=max_target_length, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    print("Tokenizing datasets...")
    tokenized_train = train_dataset.map(preprocess_function, batched=True)
    tokenized_validation = validation_dataset.map(preprocess_function, batched=True)
    
    # 4. TRAINING ARGUMENTS
    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        eval_strategy="steps",
        eval_steps=2000,
        logging_steps=500,
        save_steps=2000,
        learning_rate=3e-4,  # Slightly higher learning rate
        per_device_train_batch_size=8,  # Balanced batch size
        per_device_eval_batch_size=8,
        weight_decay=0.01,
        save_total_limit=3,
        num_train_epochs=3,  # More epochs for better learning
        predict_with_generate=True,
        fp16=True,
        push_to_hub=False,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        report_to=None,  # Disable wandb/tensorboard
    )
    
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred

        # Clean up predictions
        predictions = np.where(predictions != -100, predictions, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    
        # Replace -100 in the labels
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Format for sacrebleu (expects list of lists for references)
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
        train_dataset=tokenized_train,
        eval_dataset=tokenized_validation,
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )

    # 6. START TRAINING
    print("Starting training...")
    print("="*50)
    
    trainer.train()
    
    # Save the final model
    print("Saving final model...")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    print("Training completed successfully!")
    print(f"Model saved to: {output_dir}")

if __name__ == "__main__":
    main()
