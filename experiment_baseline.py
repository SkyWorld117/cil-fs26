import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, mean_squared_error
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODELS = {
    "siebert": "siebert/sentiment-roberta-large-english",
    "liyuan": "LiYuan/amazon-review-sentiment-analysis",
}

# For siebert, the labels are: 0 (negative), 1 (positive)
# Since we have 5 classes, we will map them as follows:
# 0-2 stars -> 0 (negative)
# 3-4 stars -> 1 (positive)

# For liyuan, there are 5 classes: 0 (1 star), 1 (2 stars), 2 (3 stars), 3 (4 stars), 4 (5 stars)
# We will use the labels as they are.

def load_train_data(csv_path: str):
    df = pd.read_csv(csv_path)
    texts = df["sentence"].astype(str).tolist()
    labels = df["label"].astype(int).to_numpy()
    return texts, labels

def infer_labels(model_name: str, texts, batch_size: int, max_length: int, device: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(model_name)
    if model.config.pad_token_id is None and tokenizer.pad_token_id is not None:
        model.config.pad_token_id = tokenizer.pad_token_id

    model.to(device)
    model.eval()

    preds = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            logits = model(**encoded).logits
            batch_preds = torch.argmax(logits, dim=-1).cpu().numpy().tolist()
            preds.extend(batch_preds)

    return np.array(preds)

def evaluate_siebert(preds, labels):
    mapped_labels = (labels >= 3).astype(int)
    accuracy = accuracy_score(mapped_labels, preds)
    return {
        "accuracy": accuracy,
        "positive_rate": float(mapped_labels.mean()),
    }

def evaluate_liyuan(preds, labels):
    accuracy = accuracy_score(labels, preds)
    mse = mean_squared_error(labels, preds)
    return {
        "accuracy": accuracy,
        "mse": mse,
    }

def run_experiment(args):
    texts, labels = load_train_data(args.csv_path)

    if args.max_length is None:
        args.max_length = 512

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loaded {len(texts)} samples from {args.csv_path}.")
    print(f"Using device: {device}")

    for model_key, model_name in MODELS.items():
        print("=" * 80)
        print(f"Running inference for {model_key}: {model_name}")

        preds = infer_labels(
            model_name=model_name,
            texts=texts,
            batch_size=args.batch_size,
            max_length=args.max_length,
            device=device,
        )

        if model_key == "siebert":
            metrics = evaluate_siebert(preds, labels)
            print(
                f"Accuracy (binary): {metrics['accuracy']:.4f} | "
                f"Positive rate (label>=3): {metrics['positive_rate']:.4f}"
            )
        else:
            metrics = evaluate_liyuan(preds, labels)
            print(
                f"Accuracy (5-class): {metrics['accuracy']:.4f} | "
                f"MSE: {metrics['mse']:.4f}"
            )

    print("=" * 80)
    print("Baseline evaluation complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv_path", type=str, default="train.csv", help="Path to train.csv.")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for inference.")
    parser.add_argument("--max_length", type=int, default=None, help="Tokenizer max length.")
    parser.add_argument("--device", type=str, default=None, help="Force device (e.g. cpu, cuda).")

    args = parser.parse_args()
    run_experiment(args)