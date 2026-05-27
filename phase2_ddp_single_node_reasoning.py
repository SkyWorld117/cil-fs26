import os
import torch
import pandas as pd
import numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)
from sklearn.metrics import mean_squared_error

MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DO_VALIDATION_SPLIT = True # Set to True to split 20% of data for validation during final training

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    # The output from regression is a single continuous value per sample
    predictions = predictions.squeeze()
    mse = mean_squared_error(labels, predictions)
    return {"mse": mse}

def model_init():
    # Ordinal regression usually treated as regression of a single continuous variable (num_labels=1)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=1, 
        ignore_mismatched_sizes=True
    )
    if model.config.pad_token_id is None:
        model.config.pad_token_id = getattr(model.config, "eos_token_id", 0)
    return model

def main():
    # Initialize TrainingArguments first to correctly parse local_rank and DDP info
    training_args = TrainingArguments(
        output_dir="./ddp_single_node_output_reasoning",
        eval_strategy="epoch" if DO_VALIDATION_SPLIT else "no",
        save_strategy="epoch" if DO_VALIDATION_SPLIT else "no",
        logging_steps=50,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        learning_rate=5e-5,
        weight_decay=0.0075,
        load_best_model_at_end=DO_VALIDATION_SPLIT,
        metric_for_best_model="mse" if DO_VALIDATION_SPLIT else None,
        greater_is_better=False,
        disable_tqdm=False,
        bf16=True, # Enable mixed precision for much faster training
        gradient_checkpointing=True, # Enable gradient checkpointing to save memory
        ddp_find_unused_parameters=False, # Optimized for DDP
        local_rank=int(os.environ.get("LOCAL_RANK", -1)),
    )

    is_main_process = training_args.local_rank in [-1, 0]

    if is_main_process:
        print("Loading datasets...")

    train_df0 = pd.read_csv("train_with_reasoning_node0_cleaned.csv")
    train_df1 = pd.read_csv("train_with_reasoning_node1_cleaned.csv")
    train_df = pd.concat([train_df0, train_df1], ignore_index=True)

    test_df0 = pd.read_csv("test_with_reasoning_node0_cleaned.csv")
    test_df1 = pd.read_csv("test_with_reasoning_node1_cleaned.csv")
    test_df = pd.concat([test_df0, test_df1], ignore_index=True)

    if is_main_process:
        print("Formatting text columns...")
    
    train_df['text'] = "Review: " + train_df['sentence'].astype(str) + "\nReasoning: " + train_df['reasoning'].astype(str)
    test_df['text'] = "Review: " + test_df['sentence'].astype(str) + "\nReasoning: " + test_df['reasoning'].astype(str)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = getattr(tokenizer, "eos_token", "<|endoftext|>")

    def tokenize_function(examples):
        return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=1024)

    def df_to_ds(df, is_test=False):
        data = {"text": df["text"].tolist()}
        if not is_test:
            data["label"] = df["label"].astype(float).tolist()
        return Dataset.from_dict(data)

    if DO_VALIDATION_SPLIT:
        if is_main_process:
            print("Splitting 20% of data for validation to monitor overfitting...")
        train_df_final, val_df_final = train_test_split(train_df, test_size=0.2, random_state=42, stratify=train_df['label'])
        
        with training_args.main_process_first(desc="mapping train and val datasets"):
            train_ds = df_to_ds(train_df_final).map(tokenize_function, batched=True)
            val_ds = df_to_ds(val_df_final).map(tokenize_function, batched=True)
            test_ds = df_to_ds(test_df, is_test=True).map(tokenize_function, batched=True)
    else:
        if is_main_process:
            print("Training on full training set...")
        val_ds = None
        
        with training_args.main_process_first(desc="mapping train and test datasets"):
            train_ds = df_to_ds(train_df).map(tokenize_function, batched=True)
            test_ds = df_to_ds(test_df, is_test=True).map(tokenize_function, batched=True)

    if is_main_process:
        print("Initializing DDP trainer...")

    trainer = Trainer(
        model_init=model_init,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )
    
    trainer.train()

    if is_main_process:
        print("Training complete. Interfering directly on concatenated test split...")
    
    predictions = trainer.predict(test_ds)
    
    # Save results only on main process
    if trainer.is_world_process_zero():
        preds = np.clip(np.round(predictions.predictions.squeeze()), 0, 4).astype(int)
        
        submission = pd.DataFrame({
            "id": test_df["id"],
            "label": preds
        })
        
        submission.to_csv("submission_ddp_single_node_reasoning.csv", index=False)
        print("Inference complete. Saved to submission_ddp_single_node_reasoning.csv")

if __name__ == "__main__":
    main()