import pandas as pd
import numpy as np
from transformers import AutoTokenizer

# MODEL_NAME = "siebert/sentiment-roberta-large-english"
MODEL_NAME = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

print("Loading data...")
try:
    df0 = pd.read_csv("train_with_reasoning_node0_cleaned.csv")
    df1 = pd.read_csv("train_with_reasoning_node1_cleaned.csv")
    df = pd.concat([df0, df1], ignore_index=True)
except FileNotFoundError:
    print("Could not find both cleaned files, falling back to node0...")
    df = pd.read_csv("train_with_reasoning_node0_cleaned.csv")

# Create the combined text identical to phase2
df['text'] = "Review: " + df['sentence'].astype(str) + "\nReasoning: " + df['reasoning'].astype(str)

print(f"Loaded {len(df)} rows. Initializing tokenizer {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Tokenizing to calculate true lengths... (this might take a moment)")
# Tokenize the entire list without truncation to get the true length of every sample
encoded_inputs = tokenizer(df['text'].tolist(), truncation=False, padding=False)
lengths = [len(input_ids) for input_ids in encoded_inputs['input_ids']]

assert len(lengths) == len(df)

p95 = np.percentile(lengths, 95)
p99 = np.percentile(lengths, 99)
max_len = np.max(lengths)
median_len = np.median(lengths)
mean_len = np.mean(lengths)

print("\n--- Token Length Statistics ---")
print(f"Sample Size: {len(lengths)} rows")
print(f"Max Length:      {max_len}")
print(f"99th Percentile: {p99:.0f}")
print(f"95th Percentile: {p95:.0f}")
print(f"Mean Length:     {mean_len:.0f}")
print(f"Median Length:   {median_len:.0f}")
print("-------------------------------")

over_512 = sum(1 for l in lengths if l > 512)
print(f"Samples > 512 tokens: {over_512} ({(over_512/len(lengths))*100:.2f}%)")
