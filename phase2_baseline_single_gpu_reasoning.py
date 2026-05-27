import os
import torch
import optuna
import pandas as pd
import numpy as np
from datasets import Dataset
from sklearn.model_selection import StratifiedKFold, train_test_split
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)
from sklearn.metrics import mean_squared_error

# MODEL_NAME = "siebert/sentiment-roberta-large-english"
# MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
DO_HP_SEARCH = False # Set to True if you want to rerun hyperparameter search
DO_VALIDATION_SPLIT = False # Set to True to split 20% of data for validation during final training

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    # The output from regression is a single continuous value per sample
    predictions = predictions.squeeze()
    mse = mean_squared_error(labels, predictions)
    return {"mse": mse}

def model_init():
    # Ordinal regression usually treated as regression of a single continuous variable (num_labels=1)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1, ignore_mismatched_sizes=True)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = model.config.eos_token_id
    return model

def main():
    # Load and concatenate datasets
    print("Loading datasets...")
    train_df0 = pd.read_csv("train_with_reasoning_node0_cleaned.csv")
    train_df1 = pd.read_csv("train_with_reasoning_node1_cleaned.csv")
    train_df = pd.concat([train_df0, train_df1], ignore_index=True)

    test_df0 = pd.read_csv("test_with_reasoning_node0_cleaned.csv")
    test_df1 = pd.read_csv("test_with_reasoning_node1_cleaned.csv")
    test_df = pd.concat([test_df0, test_df1], ignore_index=True)

    # Format the input with original sentence and generated reasoning
    print("Formatting text columns...")
    train_df['text'] = "Review: " + train_df['sentence'].astype(str) + "\nReasoning: " + train_df['reasoning'].astype(str)
    test_df['text'] = "Review: " + test_df['sentence'].astype(str) + "\nReasoning: " + test_df['reasoning'].astype(str)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(examples):
        # return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=512)
        return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=1024)

    # For HP search, we need a standard train and eval split. 
    # Use a smaller subset of the dataset (e.g., 15,000 samples) to speed up hyperparameter search.
    search_df = train_df.sample(n=min(15000, len(train_df)), random_state=42)

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Using 1 split to find hyperparams, or run Optuna over 1 validation fold
    train_idx, val_idx = next(kf.split(search_df, search_df['label']))
    
    cv_train_df = search_df.iloc[train_idx].copy()
    cv_val_df = search_df.iloc[val_idx].copy()

    # Create HF Datasets
    # We cast labels to float for MSE loss natively supported by HF AutoModelForSequenceClassification with num_labels=1
    def df_to_ds(df, is_test=False):
        data = {"text": df["text"].tolist()}
        if not is_test:
            data["label"] = df["label"].astype(float).tolist()
        return Dataset.from_dict(data)

    train_ds = df_to_ds(cv_train_df).map(tokenize_function, batched=True)
    val_ds = df_to_ds(cv_val_df).map(tokenize_function, batched=True)

    training_args = TrainingArguments(
        output_dir="./baseline_model_output_reasoning",
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3, # Used as upper bound for hp tuning
        load_best_model_at_end=True,
        metric_for_best_model="mse",
        greater_is_better=False,
        disable_tqdm=False,
        bf16=True, # Enable mixed precision for much faster training
        gradient_checkpointing=True, # Enable gradient checkpointing to save memory
    )

    trainer = Trainer(
        model_init=model_init,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )

    # Define hyperparameter search space
    def my_objective(metrics):
        return metrics["eval_mse"]

    def my_hp_space(trial):
        return {
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True),
            "num_train_epochs": trial.suggest_int("num_train_epochs", 2, 4),
            "per_device_train_batch_size": trial.suggest_categorical("per_device_train_batch_size", [8, 16, 32]),
            "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1)
        }

    print("Starting hyperparameter search...")
    if DO_HP_SEARCH:
        best_run = trainer.hyperparameter_search(
            direction="minimize",
            backend="optuna",
            hp_space=my_hp_space,
            n_trials=5,
            compute_objective=my_objective,
        )
        print(f"Best run found: {best_run.hyperparameters}")
        
        # Update arguments with best hyperparameters
        for n, v in best_run.hyperparameters.items():
            setattr(trainer.args, n, v)
    else:
        print("Bypassing hyperparameter search and using best known parameters.")
        trainer.args.learning_rate = 5e-5
        trainer.args.num_train_epochs = 2
        trainer.args.per_device_train_batch_size = 16
        trainer.args.weight_decay = 0.0075
    
    print("Training final model with best hyperparameters...")
    if DO_VALIDATION_SPLIT:
        print("Splitting 20% of data for validation to monitor overfitting...")
        train_df_final, val_df_final = train_test_split(train_df, test_size=0.2, random_state=42, stratify=train_df['label'])
        
        full_train_ds = df_to_ds(train_df_final).map(tokenize_function, batched=True)
        val_ds_final = df_to_ds(val_df_final).map(tokenize_function, batched=True)
        
        trainer.args.eval_strategy = "epoch"
        trainer.args.save_strategy = "epoch"
        trainer.args.load_best_model_at_end = True
        
        final_trainer = Trainer(
            model_init=model_init,
            args=trainer.args,
            train_dataset=full_train_ds,
            eval_dataset=val_ds_final,
            compute_metrics=compute_metrics,
            processing_class=tokenizer,
        )
    else:
        print("Training on full training set...")
        full_train_ds = df_to_ds(train_df).map(tokenize_function, batched=True)
        
        # Disable eval and save requirements for final training strictly on train_df
        trainer.args.eval_strategy = "no"
        trainer.args.save_strategy = "no"
        trainer.args.load_best_model_at_end = False

        final_trainer = Trainer(
            model_init=model_init,
            args=trainer.args,
            train_dataset=full_train_ds,
            compute_metrics=compute_metrics,
            processing_class=tokenizer,
        )
        
    final_trainer.train()

    print("Interfering directly on concatenated test split...")
    test_ds = df_to_ds(test_df, is_test=True).map(tokenize_function, batched=True)
    
    predictions = final_trainer.predict(test_ds)
    # Clip predictions to 1-5 scale range and round them if strict integer is needed, or keep discrete floats
    preds = np.clip(np.round(predictions.predictions.squeeze()), 0, 4).astype(int)
    
    submission = pd.DataFrame({
        "id": test_df["id"],
        "label": preds
    })
    
    submission.to_csv("submission_reasoning_baseline.csv", index=False)
    print("Inference complete. Saved to submission_reasoning_baseline.csv")

if __name__ == "__main__":
    main()