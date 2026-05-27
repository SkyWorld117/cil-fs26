import os
import argparse
import glob
import torch
import pandas as pd
import numpy as np
from datasets import Dataset
from sklearn.metrics import mean_squared_error
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments,
    set_seed
)

MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = predictions.squeeze()
    mse = mean_squared_error(labels, predictions)
    return {"mse": mse}

def model_init():
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=1, 
        ignore_mismatched_sizes=True
    )
    if model.config.pad_token_id is None:
        model.config.pad_token_id = model.config.eos_token_id
    return model

def load_data():
    print("Loading datasets...")
    train_df0 = pd.read_csv("train_with_reasoning_node0_cleaned.csv")
    train_df1 = pd.read_csv("train_with_reasoning_node1_cleaned.csv")
    train_df = pd.concat([train_df0, train_df1], ignore_index=True)

    test_df0 = pd.read_csv("test_with_reasoning_node0_cleaned.csv")
    test_df1 = pd.read_csv("test_with_reasoning_node1_cleaned.csv")
    test_df = pd.concat([test_df0, test_df1], ignore_index=True)

    train_df['text'] = "Review: " + train_df['sentence'].astype(str) + "\nReasoning: " + train_df['reasoning'].astype(str)
    test_df['text'] = "Review: " + test_df['sentence'].astype(str) + "\nReasoning: " + test_df['reasoning'].astype(str)
    
    return train_df, test_df

def df_to_ds(df, is_test=False):
    data = {"text": df["text"].tolist()}
    if not is_test:
        data["label"] = df["label"].astype(float).tolist()
    return Dataset.from_dict(data)

def train_and_predict(index, train_df, test_df):
    seed = 42 + index
    set_seed(seed)
    
    print(f"=== Starting Training for Model {index} (Seed: {seed}) ===")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(examples):
        return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=1024)

    train_ds = df_to_ds(train_df).map(tokenize_function, batched=True)
    test_ds = df_to_ds(test_df, is_test=True).map(tokenize_function, batched=True)

    output_dir = f"./ensemble_16_models/model_{index}"
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="no",
        save_strategy="no",
        logging_steps=50,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        load_best_model_at_end=False,
        disable_tqdm=False,
        bf16=True,
        gradient_checkpointing=True,
        learning_rate=5e-5,
        weight_decay=0.0075,
        seed=seed
    )

    trainer = Trainer(
        model_init=model_init,
        args=training_args,
        train_dataset=train_ds,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )
    
    trainer.train()
    
    print(f"=== Inference for Model {index} ===")
    predictions = trainer.predict(test_ds)
    preds = np.round(predictions.predictions.squeeze())
    
    # Save predictions
    os.makedirs("./ensemble_16_preds", exist_ok=True)
    out_file = f"./ensemble_16_preds/preds_{index}.npy"
    np.save(out_file, preds)
    print(f"Predictions saved to {out_file}.")

def aggregate_predictions():
    print("Aggregating predictions using majority voting...")
    import glob
    pred_files = glob.glob("./ensemble_16_preds/preds_*.npy")
    
    if len(pred_files) != 16:
        print(f"Warning: Expected 16 prediction files, but found {len(pred_files)}.")

    all_preds = []
    for f in pred_files:
        p = np.load(f)
        all_preds.append(p)
        
    all_preds = np.stack(all_preds, axis=0) # shape (n_models, n_samples)
    
    # Majority voting across the models
    final_preds = []
    n_samples = all_preds.shape[1]
    import scipy.stats
    mode_result = scipy.stats.mode(all_preds, axis=0, keepdims=True)
    final_preds = mode_result.mode.squeeze()
    
    final_preds = np.clip(final_preds, 0, 4).astype(int)

    test_df0 = pd.read_csv("test_with_reasoning_node0_cleaned.csv")
    test_df1 = pd.read_csv("test_with_reasoning_node1_cleaned.csv")
    test_df = pd.concat([test_df0, test_df1], ignore_index=True)
    
    submission = pd.DataFrame({
        "id": test_df["id"],
        "label": final_preds
    })
    
    out_csv = "submission_16_ensemble_voting.csv"
    submission.to_csv(out_csv, index=False)
    print(f"Ensemble complete. Saved to {out_csv}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["train", "aggregate"], required=True, 
                        help="'train' to train a model instance, 'aggregate' to vote.")
    parser.add_argument("--index", type=int, default=0, help="Model index (0-15) for training.")
    
    args = parser.parse_args()
    
    if args.mode == "train":
        train_df, test_df = load_data()
        train_and_predict(args.index, train_df, test_df)
    elif args.mode == "aggregate":
        aggregate_predictions()

if __name__ == "__main__":
    main()
