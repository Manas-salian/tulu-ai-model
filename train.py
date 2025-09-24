# train.py

import torch
from datasets import load_dataset
from run_evaluate import load
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
import numpy as np

def main():
    # 1. LOAD DATASET AND METRIC
    raw_datasets = load_dataset("ai4bharat/samanantar", "kn")
    metric = load("sacrebleu")

    # 2. TOKENIZER AND MODEL
    model_checkpoint = "t5-small"
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_checkpoint)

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

    tokenized_datasets = raw_datasets.map(preprocess_function, batched=True)
    
    # Split the dataset (since it only has a train split)
    split_datasets = tokenized_datasets["train"].train_test_split(train_size=0.99, test_size=0.01, seed=42)
    split_datasets["validation"] = split_datasets.pop("test")
    
    # 4. TRAINING ARGUMENTS
    batch_size = 16 # Adjust this based on your GPU's VRAM
    model_name = model_checkpoint.split("/")[-1]
    
    args = Seq2SeqTrainingArguments(
        f"{model_name}-finetuned-en-to-kn",
        eval_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        weight_decay=0.01,
        save_total_limit=3,
        num_train_epochs=1,
        predict_with_generate=True,
        fp16=True,  # Mixed-precision training for speed and less VRAM usage
        push_to_hub=False, # Set to False if you don't want to upload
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
        train_dataset=split_datasets["train"],
        eval_dataset=split_datasets["validation"],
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

if __name__ == "__main__":
    main()