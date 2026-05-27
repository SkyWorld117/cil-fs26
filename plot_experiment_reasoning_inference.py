import argparse
import os
from typing import List, Dict

import matplotlib.pyplot as plt


BAR_WIDTH = 0.4
# BASE_FONT_SIZE = 12
# TITLE_FONT_SIZE = 14
# ANNOTATION_FONT_SIZE = 10
# LEGEND_FONT_SIZE = 10
BASE_FONT_SIZE = 22
TITLE_FONT_SIZE = 26
ANNOTATION_FONT_SIZE = 20
LEGEND_FONT_SIZE = 18


def get_colors(count: int) -> List[tuple]:
    cmap = plt.cm.get_cmap("tab20")
    return [cmap(i) for i in range(count)]


def build_results() -> List[Dict[str, object]]:
    return [
        {
            "name": "sentiment-roberta-large-english",
            "group": "baseline",
            "accuracy": 0.8066,
            "missing": 0,
            "metric": "accuracy_binary",
        },
        {
            "name": "amazon-review-sentiment-analysis",
            "group": "baseline",
            "accuracy": 0.5913,
            "missing": 0,
            "metric": "accuracy_5class",
        },
        {
            "name": "DeepSeek-R1-Distill-Llama-70B",
            "group": "reasoning_no_steps",
            "accuracy": 0.5526,
            "missing": 9,
            "metric": "accuracy_5class",
        },
        {
            "name": "DeepSeek-R1-Distill-Qwen-1.5B",
            "group": "reasoning_no_steps",
            "accuracy": 0.2416,
            "missing": 4768,
            "metric": "accuracy_5class",
        },
        {
            "name": "DeepSeek-R1-Distill-Qwen-1.5B (R1)",
            "group": "assisted_concat",
            "accuracy": 0.4937,
            "missing": 5081,
            "metric": "accuracy_5class",
        },
        {
            "name": "DeepSeek-R1-Distill-Qwen-1.5B (R2)",
            "group": "assisted_concat",
            "accuracy": 0.3151,
            "missing": 149539,
            "metric": "accuracy_5class",
        },
    ]


def save_accuracy_plot(results: List[Dict[str, object]], output_dir: str) -> str:
    labels = [r["name"] for r in results]
    values = [r["accuracy"] for r in results]
    colors = get_colors(len(labels))
    positions = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = []
    for idx, (label, value, color) in enumerate(zip(labels, values, colors)):
        bar = ax.bar(idx, value, color=color, width=BAR_WIDTH, label=label)
        bars.append(bar[0])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy", fontsize=BASE_FONT_SIZE)
    ax.set_title("Experiment Accuracy", fontsize=TITLE_FONT_SIZE)
    ax.set_xticks(positions)
    ax.set_xticklabels([])
    ax.tick_params(axis="both", labelsize=BASE_FONT_SIZE)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
        )
    ax.legend(fontsize=LEGEND_FONT_SIZE, loc="upper right")

    fig.tight_layout()
    out_path = os.path.join(output_dir, "reasoning_inference_accuracy.pdf")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def save_missing_plot(results: List[Dict[str, object]], output_dir: str) -> str:
    labels = [r["name"] for r in results]
    values = [r["missing"] for r in results]
    colors = get_colors(len(labels))
    positions = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(11, 5))
    bars = []
    for idx, (label, value, color) in enumerate(zip(labels, values, colors)):
        bar = ax.bar(idx, value, color=color, width=BAR_WIDTH, label=label)
        bars.append(bar[0])
    ax.set_ylabel("Missing score/label", fontsize=BASE_FONT_SIZE)
    ax.set_title("Missing Predictions", fontsize=TITLE_FONT_SIZE)
    ax.set_xticks(positions)
    ax.set_xticklabels([])
    ax.tick_params(axis="both", labelsize=BASE_FONT_SIZE)

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(values) * 0.01 + 1,
            f"{value}",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
        )
    ax.legend(fontsize=LEGEND_FONT_SIZE, loc="upper right")

    fig.tight_layout()
    out_path = os.path.join(output_dir, "reasoning_inference_missing.pdf")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def save_combined_plot(results: List[Dict[str, object]], output_dir: str) -> str:
    labels = [r["name"] for r in results]
    accuracy = [r["accuracy"] for r in results]
    missing = [r["missing"] for r in results]
    colors = get_colors(len(labels))
    positions = list(range(len(labels)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 11), sharex=True)
    bars1 = []
    for idx, (label, value, color) in enumerate(zip(labels, accuracy, colors)):
        bar = ax1.bar(idx, value, color=color, width=BAR_WIDTH, label=label)
        bars1.append(bar[0])
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("Accuracy", fontsize=BASE_FONT_SIZE)
    ax1.set_title("Accuracy and Missing Predictions", fontsize=TITLE_FONT_SIZE)
    ax1.tick_params(axis="both", labelsize=BASE_FONT_SIZE)

    for bar, value in zip(bars1, accuracy):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
        )

    bars2 = []
    for idx, (label, value, color) in enumerate(zip(labels, missing, colors)):
        bar = ax2.bar(idx, value, color=color, width=BAR_WIDTH, label=label)
        bars2.append(bar[0])
    ax2.set_ylim(0, max(missing) * 1.2)
    ax2.set_ylabel("Missing score/label", fontsize=BASE_FONT_SIZE)
    ax2.set_xticks(positions)
    ax2.set_xticklabels([])
    ax2.tick_params(axis="both", labelsize=BASE_FONT_SIZE)

    for bar, value in zip(bars2, missing):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(missing) * 0.01 + 1,
            f"{value}",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
        )
    fig.legend(
        bars1,
        labels,
        fontsize=LEGEND_FONT_SIZE,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.12),
    )

    fig.tight_layout(rect=[0, 0.12, 1, 1])
    out_path = os.path.join(output_dir, "reasoning_inference_combined.pdf")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def save_side_by_side_plot(results: List[Dict[str, object]], output_dir: str) -> str:
    labels = [r["name"] for r in results]
    accuracy = [r["accuracy"] for r in results]
    missing = [r["missing"] for r in results]
    colors = get_colors(len(labels))
    positions = list(range(len(labels)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 5))
    bars1 = []
    for idx, (label, value, color) in enumerate(zip(labels, accuracy, colors)):
        bar = ax1.bar(idx, value, color=color, width=BAR_WIDTH, label=label)
        bars1.append(bar[0])
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("Accuracy", fontsize=BASE_FONT_SIZE)
    ax1.set_title("Accuracy", fontsize=TITLE_FONT_SIZE)
    ax1.set_xticks(positions)
    ax1.set_xticklabels([])
    ax1.tick_params(axis="both", labelsize=BASE_FONT_SIZE)

    for bar, value in zip(bars1, accuracy):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.015,
            f"{value:.4f}",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
        )

    bars2 = []
    for idx, (label, value, color) in enumerate(zip(labels, missing, colors)):
        bar = ax2.bar(idx, value, color=color, width=BAR_WIDTH, label=label)
        bars2.append(bar[0])
    ax2.set_ylabel("Missing score/label", fontsize=BASE_FONT_SIZE)
    ax2.set_title("Missing Predictions", fontsize=TITLE_FONT_SIZE)
    ax2.set_xticks(positions)
    ax2.set_xticklabels([])
    ax2.tick_params(axis="both", labelsize=BASE_FONT_SIZE)

    for bar, value in zip(bars2, missing):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            value + max(missing) * 0.01 + 1,
            f"{value}",
            ha="center",
            va="bottom",
            fontsize=ANNOTATION_FONT_SIZE,
        )
    fig.legend(
        bars1,
        labels,
        fontsize=LEGEND_FONT_SIZE,
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.5, 0.20),
    )

    fig.tight_layout(rect=[0, 0.20, 1, 1])
    out_path = os.path.join(output_dir, "reasoning_inference_side_by_side.pdf")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot experiment results.")
    parser.add_argument(
        "--output-dir",
        default=".",
        help="Directory to write plots into.",
    )
    parser.add_argument(
        "--skip-combined",
        action="store_true",
        help="Skip generating the combined chart.",
    )
    parser.add_argument(
        "--side-by-side",
        action="store_true",
        help="Generate a side-by-side combined chart.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    results = build_results()
    save_accuracy_plot(results, output_dir)
    save_missing_plot(results, output_dir)
    if not args.skip_combined:
        save_combined_plot(results, output_dir)
    if args.side_by_side:
        save_side_by_side_plot(results, output_dir)


if __name__ == "__main__":
    main()