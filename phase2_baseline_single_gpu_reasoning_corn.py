import os
import torch
import optuna
import pandas as pd
import numpy as np
import torch.nn.functional as F
from datasets import Dataset
from sklearn.model_selection import StratifiedKFold, train_test_split
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)
from sklearn.metrics import mean_squared_error

MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
DO_HP_SEARCH = True
DO_VALIDATION_SPLIT = False
NUM_CLASSES = 5

def corn_loss(logits, y, num_classes):
    loss = 0.0
    for i in range(num_classes - 1):
        # Only consider examples that have label >= i
        mask = y >= i
        if mask.sum() > 0:
            target = (y[mask] > i).float()
            loss += F.binary_cross_entropy_with_logits(logits[mask, i], target)
    return loss

class CornTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels") if "labels" in inputs else None
        outputs = model(**inputs)
        logits = outputs.logits
        if labels is not None:
            loss = corn_loss(logits, labels.long(), NUM_CLASSES)
        else:
            loss = None
        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    # CORN inference: count how many binary conditions are met (logit > 0)
    pred_labels = np.sum(predictions > 0, axis=1)
    mse = mean_squared_error(labels, pred_labels)
    return {"mse": mse}

def model_init():
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, 
        num_labels=NUM_CLASSES - 1, 
        ignore_mismatched_sizes=True
    )
    if model.config.pad_token_id is None:
        model.config.pad_token_id = model.config.eos_token_id
    return model

def main():
    print("Loading datasets...")
    train_df0 = pd.read_csv("train_with_reasoning_node0_cleaned.csv")
    train_df1 = pd.read_csv("train_with_reasoning_node1_cleaned.csv")
    train_df = pd.concat([train_df0, train_df1], ignore_index=True)

    test_df0 = pd.read_csv("test_with_reasoning_node0_cleaned.csv")
    test_df1 = pd.read_csv("test_with_reasoning_node1_cleaned.csv")
    test_df = pd.concat([test_df0, test_df1], ignore_index=True)

    print("Formatting text columns...")
    train_df['text'] = "Review: " + train_df['sentence'].astype(str) + "\nReasoning: " + train_df['reasoning'].astype(str)
    test_df['text'] = "Review: " + test_df['sentence'].astype(str) + "\nReasoning: " + test_df['reasoning'].astype(str)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_function(examples):
        return tokenizer(examples['text'], padding="max_length", truncation=True, max_length=1024)

    search_df = train_df.sample(n=min(15000, len(train_df)), random_state=42)
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(kf.split(search_df, search_df['label']))
    
    cv_train_df = search_df.iloc[train_idx].copy()
    cv_val_df = search_df.iloc[val_idx].copy()

    def df_to_ds(df, is_test=False):
        data = {"text": df["text"].tolist()}
        if not is_test:
            data["label"] = df["label"].astype(int).tolist()
        return Dataset.from_dict(data)

    train_ds = df_to_ds(cv_train_df).map(tokenize_function, batched=True)
    val_ds = df_to_ds(cv_val_df).map(tokenize_function, batched=True)

    training_args = TrainingArguments(
        output_dir="./baseline_model_output_reasoning_corn",
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        load_best_model_at_end=False,
        metric_for_best_model="mse",
        greater_is_better=False,
        disable_tqdm=False,
        bf16=True,
        gradient_checkpointing=True,
    )

    trainer = CornTrainer(
        model_init=model_init,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )

    print("Starting hyperparameter search...")
    if DO_HP_SEARCH:
        def my_objective(metrics): return metrics["eval_mse"]
        def my_hp_space(trial):
            return {
                "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True),
                "num_train_epochs": trial.suggest_int("num_train_epochs", 2, 4),
                "per_device_train_batch_size": trial.suggest_categorical("per_device_train_batch_size", [8, 16, 32]),
                "weight_decay": trial.suggest_float("weight_decay", 0.0, 0.1)
            }
        best_run = trainer.hyperparameter_search(
            direction="minimize", backend="optuna", hp_space=my_hp_space, n_trials=5, compute_objective=my_objective,
        )
        print(f"Best run found: {best_run.hyperparameters}")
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
        train_df_final, val_df_final = train_test_split(train_df, test_size=0.2, random_state=42, stratify=train_df['label'])
        full_train_ds = df_to_ds(train_df_final).map(tokenize_function, batched=True)
        val_ds_final = df_to_ds(val_df_final).map(tokenize_function, batched=True)
        
        trainer.args.eval_strategy = "epoch"
        trainer.args.save_strategy = "epoch"
        trainer.args.load_best_model_at_end = True
        
        final_trainer = CornTrainer(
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
        
        trainer.args.eval_strategy = "no"
        trainer.args.save_strategy = "no"
        trainer.args.load_best_model_at_end = False

        final_trainer = CornTrainer(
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
    preds = np.sum(predictions.predictions > 0, axis=1)
    
    submission = pd.DataFrame({
        "id": test_df["id"],
        "label": preds
    })
    
    submission.to_csv("submission_reasoning_baseline_corn.csv", index=False)
    print("Inference complete. Saved to submission_reasoning_baseline_corn.csv")

if __name__ == "__main__":
    main()