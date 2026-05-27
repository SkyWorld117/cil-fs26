import os
import glob
import json
import numpy as np
import matplotlib.pyplot as plt

def main():
    results_dir = "./experiment_results"
    font_size_base = 22
    font_size_title = 26
    font_size_annotation = 20
    font_size_legend = 17
    bar_width = 0.2

    # Collect metrics for each setup
    # Setup key: (model_name, data_type)
    results = {
        "mse": {},
        "accuracy": {},
    }

    json_files = glob.glob(os.path.join(results_dir, "result_*.json"))
    for file in json_files:
        with open(file, 'r') as f:
            data = json.load(f)
            
            model = data.get("model", "unknown")
            model_short = model.split("/")[-1]
            data_type = data.get("data_type", "unknown")
            mse = data.get("eval_mse", None)
            acc = data.get("eval_accuracy", None)

            key = (model_short, data_type)
            if mse is not None:
                results["mse"].setdefault(key, []).append(mse)
            if acc is not None:
                results["accuracy"].setdefault(key, []).append(acc)

    def compute_stats(metric_results):
        stats = {}
        for key, values in metric_results.items():
            stats[key] = {
                "mean": np.mean(values),
                "std": np.std(values),
                "count": len(values),
            }
        return stats

    def plot_metrics_side_by_side(metric_specs, filename):
        stats_by_metric = {name: compute_stats(results[name]) for name, _, _ in metric_specs}
        if all(not stats for stats in stats_by_metric.values()):
            print("No results found. Skipping plot.")
            return

        models = sorted({k[0] for stats in stats_by_metric.values() for k in stats.keys()})
        data_types = sorted({k[1] for stats in stats_by_metric.values() for k in stats.keys()})

        if not models or not data_types:
            print("No model/data_type combinations found. Skipping plot.")
            return

        x = np.arange(len(data_types))
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(models), 1)))

        fig, axes = plt.subplots(1, len(metric_specs), figsize=(12, 5), sharey=False)
        if len(metric_specs) == 1:
            axes = [axes]

        for ax, (metric_name, metric_label, lower_is_better) in zip(axes, metric_specs):
            stats = stats_by_metric[metric_name]
            for i, model in enumerate(models):
                means = []
                stds = []
                has_data = []
                for data_type in data_types:
                    key = (model, data_type)
                    if key in stats:
                        means.append(stats[key]["mean"])
                        stds.append(stats[key]["std"])
                        has_data.append(True)
                    else:
                        means.append(0)
                        stds.append(0)
                        has_data.append(False)

                offset = (i - (len(models) - 1) / 2) * bar_width
                bars = ax.bar(
                    x + offset,
                    means,
                    bar_width,
                    yerr=stds,
                    label=model,
                    capsize=4,
                    color=colors[i % len(colors)],
                )
                for bar, mean, std, ok in zip(bars, means, stds, has_data):
                    if not ok:
                        continue
                    label = f"{mean:.3f}±{std:.3f}"
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        mean + std,
                        label,
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=font_size_annotation,
                    )

            ax.set_ylabel(metric_label, fontsize=font_size_base)
            ax.set_title(f"{metric_label} by Data Type", fontsize=font_size_title)
            ax.set_xticks(x)
            ax.set_xticklabels(data_types, ha="right", fontsize=font_size_base)
            ax.tick_params(axis="y", labelsize=font_size_base)

            if lower_is_better:
                all_means = [s["mean"] for s in stats.values()]
                all_stds = [s["std"] for s in stats.values()]
                if all_means and all_stds:
                    min_val = min([m - s for m, s in zip(all_means, all_stds)])
                    ax.set_ylim(bottom=max(0, min_val * 0.9))
            else:
                ax.set_ylim(0, 1)

        handles, labels = axes[0].get_legend_handles_labels()
        ncol = min(4, max(1, len(labels)))
        fig.legend(
            handles,
            labels,
            title="Model",
            fontsize=font_size_legend,
            title_fontsize=font_size_legend,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.02),
            ncol=ncol,
        )
        fig.subplots_adjust(bottom=0.25)
        plt.tight_layout(rect=(0, 0.1, 0.98, 1))
        plt.savefig(filename, dpi=300)
        print(f"Plot saved to {filename}")

        for metric_name, metric_label, _ in metric_specs:
            stats = stats_by_metric[metric_name]
            print(f"\nSummary Statistics ({metric_label}):")
            for key, stat in stats.items():
                print(
                    f"Model: {key[0]} | Data: {key[1]} | Mean {metric_label}: {stat['mean']:.4f} ± {stat['std']:.4f} (from {stat['count']} runs)"
                )

    def plot_metrics_vertical(metric_specs, filename):
        stats_by_metric = {name: compute_stats(results[name]) for name, _, _ in metric_specs}
        if all(not stats for stats in stats_by_metric.values()):
            print("No results found. Skipping plot.")
            return

        models = sorted({k[0] for stats in stats_by_metric.values() for k in stats.keys()})
        data_types = sorted({k[1] for stats in stats_by_metric.values() for k in stats.keys()})

        if not models or not data_types:
            print("No model/data_type combinations found. Skipping plot.")
            return

        x = np.arange(len(data_types))
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(models), 1)))

        fig, axes = plt.subplots(len(metric_specs), 1, figsize=(10, 13.75), sharey=False)
        if len(metric_specs) == 1:
            axes = [axes]

        for ax, (metric_name, metric_label, lower_is_better) in zip(axes, metric_specs):
            stats = stats_by_metric[metric_name]
            for i, model in enumerate(models):
                means = []
                stds = []
                has_data = []
                for data_type in data_types:
                    key = (model, data_type)
                    if key in stats:
                        means.append(stats[key]["mean"])
                        stds.append(stats[key]["std"])
                        has_data.append(True)
                    else:
                        means.append(0)
                        stds.append(0)
                        has_data.append(False)

                offset = (i - (len(models) - 1) / 2) * bar_width
                bars = ax.bar(
                    x + offset,
                    means,
                    bar_width,
                    yerr=stds,
                    label=model,
                    capsize=4,
                    color=colors[i % len(colors)],
                )
                for bar, mean, std, ok in zip(bars, means, stds, has_data):
                    if not ok:
                        continue
                    label = f"{mean:.3f}±{std:.3f}"
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        mean + std,
                        label,
                        ha="center",
                        va="bottom",
                        rotation=90,
                        fontsize=font_size_annotation,
                    )

            ax.set_ylabel(metric_label, fontsize=font_size_base)
            ax.set_title(f"{metric_label} by Data Type", fontsize=font_size_title)
            ax.set_xticks(x)
            ax.set_xticklabels(data_types, ha="right", fontsize=font_size_base)
            ax.tick_params(axis="y", labelsize=font_size_base)

            if lower_is_better:
                all_means = [s["mean"] for s in stats.values()]
                all_stds = [s["std"] for s in stats.values()]
                ax.set_ylim(bottom=0)
                ax.set_ylim(top=max(all_means) * 1.5 if all_means else 1)
            else:
                ax.set_ylim(0, 1)

        handles, labels = axes[0].get_legend_handles_labels()
        ncol = 2 if len(labels) >= 2 else 1
        fig.legend(
            handles,
            labels,
            fontsize=font_size_legend,
            title_fontsize=font_size_legend,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.00),
            ncol=ncol,
        )
        fig.subplots_adjust(bottom=0.18)
        plt.tight_layout(rect=(0, 0.06, 0.98, 1))
        plt.savefig(filename, dpi=300)
        print(f"Plot saved to {filename}")

    metric_specs = [
        ("mse", "Evaluation MSE", True),
        ("accuracy", "Evaluation Accuracy", False),
    ]
    plot_metrics_side_by_side(metric_specs, "experiment_results_plot.pdf")
    plot_metrics_vertical(metric_specs, "experiment_results_plot_vertical.pdf")

if __name__ == "__main__":
    main()
