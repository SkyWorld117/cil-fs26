import os
import argparse
import pandas as pd
import numpy as np
import json
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from datasets import Dataset
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments,
    set_seed
)

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = predictions.squeeze()
    mse = mean_squared_error(labels, predictions)
    # Convert regression outputs to nearest class for accuracy.
    rounded_preds = np.rint(predictions).astype(int)
    rounded_preds = np.clip(rounded_preds, 0, 4)
    label_ints = labels.astype(int)
    accuracy = (rounded_preds == label_ints).mean()
    return {"mse": mse, "accuracy": accuracy}

def load_and_prepare_data(data_type, run_index=42):
    """
    Loads data and splits 80/20 train/test. Use run_index for the split seed to vary the test set.
    """
    print(f"Loading datasets for data type: {data_type}...")
    
    if data_type == "reasoning":
        df0 = pd.read_csv("train_with_reasoning_node0_cleaned.csv")
        df1 = pd.read_csv("train_with_reasoning_node1_cleaned.csv")
        df = pd.concat([df0, df1], ignore_index=True)
        # Create full text with reasoning
        df['text'] = "Review: " + df['sentence'].astype(str) + "\nReasoning: " + df['reasoning'].astype(str)
    else:  # original
        df = pd.read_csv("train.csv")
        df['text'] = df['sentence'].astype(str)

    # 80/20 split with stratification to preserve label balance.
    train_df, val_df = train_test_split(
        df,
        test_size=0.2,
        random_state=42 + run_index,
        stratify=df["label"],
    )
    
    print(f"Train size: {len(train_df)}, Val size: {len(val_df)}")
    return train_df, val_df

def df_to_ds(df):
    data = {
        "text": df["text"].tolist(),
        "label": df["label"].astype(float).tolist()
    }
    return Dataset.from_dict(data)

def run_experiment(args):
    seed = 42 + args.run_index
    set_seed(seed)
    
    print(f"=== Starting Experiment | Model: {args.model_name_or_path} | Data: {args.data_type} | Run: {args.run_index} (Seed: {seed}) ===")
    
    train_df, val_df = load_and_prepare_data(args.data_type, args.run_index)
    
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(examples):
        if ("roberta" in args.model_name_or_path.lower() or "amazon" in args.model_name_or_path.lower()):
            return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=512) # Roberta has a max length of 512
        else:
            return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=1024) # Use 1024 for models that support it (like DeepSeek)

    train_ds = df_to_ds(train_df).map(tokenize_function, batched=True)
    val_ds = df_to_ds(val_df).map(tokenize_function, batched=True)

    def model_init():
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_name_or_path, 
            num_labels=1, 
            ignore_mismatched_sizes=True
        )
        model.config.num_labels = 1
        model.config.problem_type = "regression"
        if model.config.pad_token_id is None:
            model.config.pad_token_id = model.config.eos_token_id
        return model

    model_short_name = args.model_name_or_path.split("/")[-1]
    output_dir = f"./experiment_results/{model_short_name}_{args.data_type}/run_{args.run_index}"
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",      # Evaluate at the end of every epoch
        save_strategy="no",
        logging_steps=50,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        load_best_model_at_end=False,
        metric_for_best_model="mse",
        greater_is_better=False,
        disable_tqdm=False,
        bf16=True,
        # bf16=True if "deepseek" in args.model_name_or_path.lower() or "roberta" in args.model_name_or_path.lower() else False, # Use bf16 for both DeepSeek and RoBERTa if supported by GPU
        gradient_checkpointing=True,
        learning_rate=args.lr,
        weight_decay=0.01,
        seed=seed
    )

    trainer = Trainer(
        model_init=model_init,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds, # The 20% validation split
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )
    
    trainer.train()
    
    print(f"=== Final Evaluation for Run {args.run_index} ===")
    eval_results = trainer.evaluate()
    
    print(f"Eval Results: {eval_results}")
    
    model_short_name = args.model_name_or_path.split("/")[-1]
    
    # Save the result tracking metrics to a master CSV/JSON
    os.makedirs("./experiment_results", exist_ok=True)
    metrics_file = f"./experiment_results/result_{model_short_name}_{args.data_type}_run{args.run_index}.json"
    
    result_entry = {
        "model": args.model_name_or_path,
        "data_type": args.data_type,
        "run_index": args.run_index,
        "seed": seed,
        "eval_mse": eval_results.get("eval_mse"),
        "eval_accuracy": eval_results.get("eval_accuracy"),
        "eval_loss": eval_results.get("eval_loss"),
        "epochs": args.epochs,
        "learning_rate": args.lr
    }

    with open(metrics_file, "w") as f:
        json.dump(result_entry, f, indent=4)
        
    print(f"Results recorded in {metrics_file}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True, 
                        help="HuggingFace model name or path (e.g. siebert/sentiment-roberta-large-english).")
    parser.add_argument("--data_type", type=str, choices=["original", "reasoning"], required=True, 
                        help="Whether to use 'original' text or 'reasoning' augmented text.")
    parser.add_argument("--run_index", type=int, default=0, help="Run index (0-7) for seeds and split randomness.")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for training and evaluation.")
    parser.add_argument("--epochs", type=int, default=2, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate.")

    args = parser.parse_args()
    run_experiment(args)
