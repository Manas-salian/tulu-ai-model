# train_optimized.py
# Optimized for 6GB GPU with frequent checkpointing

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
    output_dir = "t5-small-finetuned-en-to-kn-optimized"
    
    # Load tokenizer and model
    print("Loading tokenizer and model...")
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint)
    
    # Load metric
    metric = load("sacrebleu")
    
    # 2. LOAD AND PREPARE DATASET (SMALLER FOR FASTER TRAINING)
    print("Loading dataset...")
    raw_datasets = load_dataset("ai4bharat/samanantar", "kn", split="train")
    
    # Use a smaller, more manageable subset
    print("Creating train/validation split...")
    shuffled_dataset = raw_datasets.shuffle(seed=42)
    
    # Much smaller dataset for faster training and testing
    train_size = 25000   # 25K examples for training
    val_size = 1000      # 1K examples for validation
    
    train_dataset = shuffled_dataset.select(range(train_size))
    validation_dataset = shuffled_dataset.select(range(train_size, train_size + val_size))
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(validation_dataset)}")
    
    # 3. PREPROCESSING
    prefix = "translate English to Kannada: "
    max_input_length = 64   # Reduced from 128 to save memory
    max_target_length = 64  # Reduced from 128 to save memory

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
    
    # 4. OPTIMIZED TRAINING ARGUMENTS FOR 6GB GPU
    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        eval_strategy="steps",
        eval_steps=500,          # Evaluate every 500 steps (more frequent)
        logging_steps=100,       # Log every 100 steps
        save_steps=500,          # Save checkpoint every 500 steps (more frequent)
        learning_rate=5e-4,      # Higher learning rate for faster convergence
        per_device_train_batch_size=4,   # Smaller batch size for 6GB GPU
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2,   # Effective batch size = 4 * 2 = 8
        weight_decay=0.01,
        save_total_limit=5,      # Keep more checkpoints
        num_train_epochs=2,      # More epochs for better learning
        predict_with_generate=True,
        fp16=True,               # Essential for 6GB GPU
        dataloader_pin_memory=False,  # Save memory
        push_to_hub=False,
        load_best_model_at_end=True,
        metric_for_best_model="bleu",
        greater_is_better=True,
        report_to=None,          # Disable wandb/tensorboard to save memory
        remove_unused_columns=True,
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

        # Format for sacrebleu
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
    print("Starting optimized training...")
    print(f"Total steps: ~{len(tokenized_train) // (args.per_device_train_batch_size * args.gradient_accumulation_steps) * args.num_train_epochs}")
    print("=" * 60)
    
    try:
        trainer.train()
        
        # Save the final model
        print("Saving final model...")
        trainer.save_model()
        tokenizer.save_pretrained(output_dir)
        
        print("Training completed successfully!")
        print(f"Model saved to: {output_dir}")
        
    except KeyboardInterrupt:
        print("\n" + "=" * 60)
        print("Training interrupted by user.")
        
        # Check if we have any checkpoints
        checkpoints = []
        if os.path.exists(output_dir):
            for item in os.listdir(output_dir):
                if item.startswith("checkpoint-"):
                    checkpoints.append(item)
        
        if checkpoints:
            latest_checkpoint = max(checkpoints, key=lambda x: int(x.split("-")[1]))
            print(f"Latest checkpoint available: {output_dir}/{latest_checkpoint}")
            print("You can test translation with:")
            print(f"python translate_improved.py 'Hello world'")
        else:
            print("No checkpoints were saved. Training was stopped too early.")
            print("Restart training to get a working model.")
        
    except Exception as e:
        print(f"Training error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
