import ast
import glob
import os
import re

import matplotlib.pyplot as plt
import numpy as np

LOG_DIR = "./experiment_results_v2/logs"
OUTPUT_PATH = "experiment_results_v2/training_loss_plot.pdf"

RUN_LINE_RE = re.compile(r"Running Model: (.+?) \| Data Type: (.+?) \| Run ID: (\d+)")


def parse_log_file(path):
    model = None
    data_type = None
    losses = []

    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            run_match = RUN_LINE_RE.search(line)
            if run_match:
                model = run_match.group(1).strip()
                data_type = run_match.group(2).strip()
                continue

            if line.startswith("{") and "'loss'" in line and "'epoch'" in line:
                try:
                    record = ast.literal_eval(line)
                except (ValueError, SyntaxError):
                    continue
                if "loss" in record and "epoch" in record:
                    losses.append((float(record["epoch"]), float(record["loss"])))

    if model is None or data_type is None or not losses:
        return None

    model_short = model.split("/")[-1]
    return model_short, data_type, losses


def aggregate_runs(runs):
    epoch_map = {}
    for run in runs:
        for epoch, loss in run:
            epoch_map.setdefault(epoch, []).append(loss)

    epochs = sorted(epoch_map.keys())
    means = [np.mean(epoch_map[e]) for e in epochs]
    stds = [np.std(epoch_map[e]) for e in epochs]
    return epochs, means, stds


def main():
    logs = glob.glob(os.path.join(LOG_DIR, "*.out"))
    if not logs:
        print(f"No log files found in {LOG_DIR}")
        return

    grouped = {}
    for path in logs:
        parsed = parse_log_file(path)
        if parsed is None:
            continue
        model_short, data_type, losses = parsed
        key = (model_short, data_type)
        grouped.setdefault(key, []).append(losses)

    if not grouped:
        print("No training loss data found in logs.")
        return

    plt.figure(figsize=(12, 7))

    for (model_short, data_type), runs in sorted(grouped.items()):
        epochs, means, stds = aggregate_runs(runs)
        label = f"{model_short} | {data_type}"
        plt.plot(epochs, means, label=label)
        plt.fill_between(epochs, np.array(means) - np.array(stds), np.array(means) + np.array(stds), alpha=0.2)

    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Training Loss by Model and Data Type (Mean ± Std)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=300)
    print(f"Plot saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
