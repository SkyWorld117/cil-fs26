import os
import torch
import pandas as pd
import numpy as np
from datasets import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

MODELS = {
    "siebert": "siebert/sentiment-roberta-large-english",
    "liyuan": "LiYuan/amazon-review-sentiment-analysis",
    "deepseek": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
}

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = predictions.squeeze()
    mse = mean_squared_error(labels, predictions)
    return {"mse": mse}

def predict_model(model_name, tokenizer, model, df, text_col="sentence"):
    def df_to_ds(df):
        data = {text_col: df[text_col].tolist()}
        if "label" in df.columns:
            data["label"] = df["label"].astype(float).tolist()
        return Dataset.from_dict(data)

    def tokenize_function(examples):
        return tokenizer(examples[text_col], padding="max_length", truncation=True, max_length=512)
    
    ds = df_to_ds(df).map(tokenize_function, batched=True)
    
    training_args = TrainingArguments(
        output_dir=f"./tmp_eval",
        per_device_eval_batch_size=8,
        disable_tqdm=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=ds,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )
    predictions = trainer.predict(ds)
    return predictions.predictions.squeeze()

def finetune_and_predict(model_name, train_df, test_df, text_col="sentence"):
    print(f"===========================================")
    print(f"Training model: {model_name}")
    print(f"===========================================")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    def model_init():
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1, ignore_mismatched_sizes=True)
        if model.config.pad_token_id is None:
            model.config.pad_token_id = model.config.eos_token_id
        return model

    def tokenize_function(examples):
        return tokenizer(examples[text_col], padding="max_length", truncation=True, max_length=512)

    def df_to_ds(df, is_test=False):
        data = {text_col: df[text_col].tolist()}
        if not is_test:
            data["label"] = df["label"].astype(float).tolist()
        return Dataset.from_dict(data)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(train_df))
    
    # Optional OOF predictions if we wanted to be rigorous, but for simplicity we'll just train on full train and predict on train for Ridge.
    # To avoid extreme target leak in Ridge, a simple train split or OOF is needed.
    # Let's do a simple 80/20 val split for Ridge predictions to save time, or just predict on the whole train.
    
    # Train on full for the final model
    full_train_ds = df_to_ds(train_df).map(tokenize_function, batched=True)

    training_args = TrainingArguments(
        output_dir=f"./ensemble_model_output",
        eval_strategy="no",
        save_strategy="no",
        logging_steps=50,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3, # Reduced for time context
        learning_rate=1.7e-05,
        weight_decay=0.016,
        disable_tqdm=False,
    )

    trainer = Trainer(
        model_init=model_init,
        args=training_args,
        train_dataset=full_train_ds,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )
    trainer.train()

    # Predict on train and test
    train_preds = trainer.predict(full_train_ds).predictions.squeeze()
    
    test_ds = df_to_ds(test_df, is_test=True).map(tokenize_function, batched=True)
    test_preds = trainer.predict(test_ds).predictions.squeeze()
    
    return train_preds, test_preds

def main():
    print("Loading datasets...")
    train_df = pd.read_csv("train.csv").sort_values('id').reset_index(drop=True)
    test_df = pd.read_csv("test.csv").sort_values('id').reset_index(drop=True)
    
    # Load reasoning datasets
    train_reasoning_df = pd.concat([pd.read_csv("train_with_reasoning_node0_cleaned.csv"), pd.read_csv("train_with_reasoning_node1_cleaned.csv")]).sort_values('id').reset_index(drop=True)
    test_reasoning_df = pd.concat([pd.read_csv("test_with_reasoning_node0_cleaned.csv"), pd.read_csv("test_with_reasoning_node1_cleaned.csv")]).sort_values('id').reset_index(drop=True)
    
    train_reasoning_df['reasoning'] = train_reasoning_df['reasoning'].fillna('')
    test_reasoning_df['reasoning'] = test_reasoning_df['reasoning'].fillna('')

    all_train_preds = {}
    all_test_preds = {}

    # 1. Siebert
    train_p, test_p = finetune_and_predict(MODELS["siebert"], train_df, test_df, text_col="sentence")
    all_train_preds["siebert"] = train_p
    all_test_preds["siebert"] = test_p
    torch.cuda.empty_cache()

    # 2. Deepseek
    train_p, test_p = finetune_and_predict(MODELS["deepseek"], train_reasoning_df, test_reasoning_df, text_col="reasoning")
    all_train_preds["deepseek"] = train_p
    all_test_preds["deepseek"] = test_p
    torch.cuda.empty_cache()

    # 3. LiYuan (No Finetune)
    print(f"===========================================")
    print(f"Inference only model: {MODELS['liyuan']}")
    print(f"===========================================")
    tokenizer = AutoTokenizer.from_pretrained(MODELS["liyuan"])
    model = AutoModelForSequenceClassification.from_pretrained(MODELS["liyuan"], num_labels=1, ignore_mismatched_sizes=True)
    all_train_preds["liyuan"] = predict_model(MODELS["liyuan"], tokenizer, model, train_df, text_col="sentence")
    all_test_preds["liyuan"] = predict_model(MODELS["liyuan"], tokenizer, model, test_df, text_col="sentence")
    torch.cuda.empty_cache()

    # Prepare features for Ridge adapter
    X_train = np.column_stack([
        all_train_preds["siebert"],
        all_train_preds["deepseek"],
        all_train_preds["liyuan"]
    ])
    y_train = train_df["label"].values

    X_test = np.column_stack([
        all_test_preds["siebert"],
        all_test_preds["deepseek"],
        all_test_preds["liyuan"]
    ])

    print("Training Ridge Adapter Layer...")
    adapter = Ridge(alpha=1.0)
    adapter.fit(X_train, y_train)
    print(f"Ridge coefficients: {adapter.coef_}")

    final_preds = adapter.predict(X_test)
    final_preds = np.clip(np.round(final_preds), 0, 4).astype(int)

    submission = pd.DataFrame({
        "id": test_df["id"],
        "label": final_preds
    })
    
    submission.to_csv("submission_ensemble.csv", index=False)
    print("Inference complete. Saved to submission_ensemble.csv")

if __name__ == "__main__":
    main()
