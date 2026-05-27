import os
import sys
import argparse
import subprocess
import torch
import optuna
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
from torch.utils.data import DataLoader
from tqdm import tqdm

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

def extract_embeddings(model_name, model_path_or_name, df, text_col="sentence"):
    print(f"[Worker] Extracting embeddings for {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForSequenceClassification.from_pretrained(model_path_or_name, output_hidden_states=True, ignore_mismatched_sizes=True)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = model.config.eos_token_id
        
    model.cuda()
    model.eval()

    def df_to_ds(df):
        data = {text_col: df[text_col].tolist()}
        return Dataset.from_dict(data)

    def tokenize_function(examples):
        return tokenizer(examples[text_col], padding="max_length", truncation=True, max_length=512)

    ds = df_to_ds(df).map(tokenize_function, batched=True)
    ds.set_format(type='torch', columns=['input_ids', 'attention_mask'])
    
    loader = DataLoader(ds, batch_size=16, shuffle=False)
    
    all_embeddings = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Inference {model_name}"):
            input_ids = batch['input_ids'].cuda()
            attention_mask = batch['attention_mask'].cuda()
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            hidden_states = outputs.hidden_states[-1] 
            
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_embeddings = torch.sum(hidden_states * mask_expanded, 1)
            sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
            embeddings = sum_embeddings / sum_mask
            
            all_embeddings.append(embeddings.cpu().numpy())
            
    return np.vstack(all_embeddings)

def finetune_model(model_name, train_df, text_col="sentence"):
    print(f"===========================================")
    print(f"[Worker] Finetuning model: {model_name}")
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

    def df_to_ds(df):
        data = {text_col: df[text_col].tolist(), "label": df["label"].astype(float).tolist()}
        return Dataset.from_dict(data)

    search_df = train_df.sample(frac=0.1, random_state=42)
    train_search_df = search_df.sample(frac=0.8, random_state=42)
    val_search_df = search_df.drop(train_search_df.index)

    train_ds = df_to_ds(train_search_df).map(tokenize_function, batched=True)
    val_ds = df_to_ds(val_search_df).map(tokenize_function, batched=True)

    model_safe_name = model_name.replace("/", "_")
    output_dir = f"./ensemble_output_{model_safe_name}"

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=2,
        load_best_model_at_end=False,
        metric_for_best_model="mse",
        greater_is_better=False,
        disable_tqdm=False,
        bf16=True,
    )

    trainer = Trainer(
        model_init=model_init,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )

    def my_objective(metrics):
        return metrics["eval_mse"]

    def my_hp_space(trial):
        return {
            "learning_rate": trial.suggest_float("learning_rate", 1e-5, 5e-5, log=True),
            "num_train_epochs": trial.suggest_int("num_train_epochs", 2, 5),
            "per_device_train_batch_size": trial.suggest_categorical("per_device_train_batch_size", [8, 16, 32]),
        }

    print(f"Starting optional Optuna hyperparameter search for {model_name}...")
    best_run = trainer.hyperparameter_search(
        direction="minimize",
        backend="optuna",
        hp_space=my_hp_space,
        n_trials=10,
        compute_objective=my_objective,
    )
    print(f"Best run found: {best_run.hyperparameters}")
    for n, v in best_run.hyperparameters.items():
        setattr(trainer.args, n, v)
        
    print(f"Training final model on full training set for {model_name}...")
    full_train_ds = df_to_ds(train_df).map(tokenize_function, batched=True)

    trainer.args.eval_strategy = "no"
    trainer.args.save_strategy = "epoch"
    
    final_trainer = Trainer(
        model_init=model_init,
        args=trainer.args,
        train_dataset=full_train_ds,
        compute_metrics=compute_metrics,
        processing_class=tokenizer,
    )
    final_trainer.train()
    
    best_model_path = os.path.join(output_dir, "final_model")
    final_trainer.save_model(best_model_path)
    
    del trainer, final_trainer
    torch.cuda.empty_cache()
    
    return best_model_path

def do_worker_task(task_name):
    print("Loading datasets for worker...")
    train_df = pd.read_csv("train.csv").sort_values('id').reset_index(drop=True)
    test_df = pd.read_csv("test.csv").sort_values('id').reset_index(drop=True)
    
    train_reasoning_df = pd.concat([pd.read_csv("train_with_reasoning_node0_cleaned.csv"), pd.read_csv("train_with_reasoning_node1_cleaned.csv")]).sort_values('id').reset_index(drop=True)
    test_reasoning_df = pd.concat([pd.read_csv("test_with_reasoning_node0_cleaned.csv"), pd.read_csv("test_with_reasoning_node1_cleaned.csv")]).sort_values('id').reset_index(drop=True)
    
    train_reasoning_df['reasoning'] = train_reasoning_df['reasoning'].fillna('')
    test_reasoning_df['reasoning'] = test_reasoning_df['reasoning'].fillna('')

    if task_name == "siebert":
        model_path = finetune_model(MODELS["siebert"], train_df, text_col="sentence")
        train_feat = extract_embeddings(MODELS["siebert"], model_path, train_df, text_col="sentence")
        test_feat = extract_embeddings(MODELS["siebert"], model_path, test_df, text_col="sentence")
    elif task_name == "deepseek":
        model_path = finetune_model(MODELS["deepseek"], train_reasoning_df, text_col="reasoning")
        train_feat = extract_embeddings(MODELS["deepseek"], model_path, train_reasoning_df, text_col="reasoning")
        test_feat = extract_embeddings(MODELS["deepseek"], model_path, test_reasoning_df, text_col="reasoning")
    elif task_name == "liyuan":
        train_feat = extract_embeddings(MODELS["liyuan"], MODELS["liyuan"], train_df, text_col="sentence")
        test_feat = extract_embeddings(MODELS["liyuan"], MODELS["liyuan"], test_df, text_col="sentence")
    else:
        raise ValueError(f"Unknown task: {task_name}")

    # Save to disk to avoid multiprocessing IPC bottleneck and pickling issues
    np.save(f"{task_name}_train_feats.npy", train_feat)
    np.save(f"{task_name}_test_feats.npy", test_feat)
    print(f"[Worker] Task {task_name} finished successfully.")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="master", help="Which task to run")
    args = parser.parse_args()

    if args.task == "master":
        print("Launching independent subprocesses on separate GPUs...")
        # Dictionary of task names and target GPUs
        tasks = [("siebert", 0), ("deepseek", 1), ("liyuan", 2)]
        processes = []
        
        for task_name, gpu_id in tasks:
            env = os.environ.copy()
            # Explicitly force this subprocess to ONLY see one GPU
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            print(f"Starting Subprocess -> Task: {task_name} on GPU: {gpu_id}")
            cmd = [sys.executable, sys.argv[0], "--task", task_name]
            p = subprocess.Popen(cmd, env=env)
            processes.append((task_name, p))
            
        for task_name, p in processes:
            p.wait()
            if p.returncode != 0:
                print(f"Error: Subprocess task {task_name} failed with return code {p.returncode}")
                sys.exit(1)

        print("All subprocesses finished. Loading extracted features from disk...")
        train_df = pd.read_csv("train.csv").sort_values('id').reset_index(drop=True)
        test_df = pd.read_csv("test.csv").sort_values('id').reset_index(drop=True)

        all_train_feats = [np.load(f"{name}_train_feats.npy") for name in ["siebert", "deepseek", "liyuan"]]
        all_test_feats = [np.load(f"{name}_test_feats.npy") for name in ["siebert", "deepseek", "liyuan"]]

        X_train = np.column_stack(all_train_feats)
        y_train = train_df["label"].values

        X_test = np.column_stack(all_test_feats)

        print("Training Ridge Adapter Layer on Embeddings...")
        adapter = Ridge(alpha=1.0)
        adapter.fit(X_train, y_train)

        final_preds = adapter.predict(X_test)
        final_preds = np.clip(np.round(final_preds), 0, 4).astype(int)

        submission = pd.DataFrame({
            "id": test_df["id"],
            "label": final_preds
        })
        
        submission.to_csv("submission_ensemble.csv", index=False)
        print("Inference complete. Saved to submission_ensemble.csv")
    else:
        # We are a worker
        do_worker_task(args.task)

if __name__ == "__main__":
    main()
