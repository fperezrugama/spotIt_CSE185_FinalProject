
from pathlib import Path
import json

import matplotlib.pyplot as plt


METRICS = {
    "accuracy": "Accuracy",
    "macro_precision": "Macro Precision",
    "macro_recall": "Macro Recall",
    "macro_f1_score": "Macro F1-score",
    "weighted_precision": "Weighted Precision",
    "weighted_recall": "Weighted Recall",
    "weighted_f1_score": "Weighted F1-score",
}


def load_evaluation_results(file_path):
    """Load and validate a model's evaluation results."""

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Evaluation results not found: {file_path}"
        )

    with open(file_path, "r") as file:
        results = json.load(file)

    for metric in METRICS:
        if metric not in results:
            raise ValueError(
                f"Missing metric '{metric}' in {file_path}"
            )

        if not isinstance(results[metric], (int, float)):
            raise ValueError(
                f"Metric '{metric}' must be numeric."
            )

    return results


def compare_models(
    custom_cnn_path="results/custom_cnn/evaluation_metrics.json",
    resnet18_path="results/resnet18/evaluation_metrics.json",
    output_dir="results/comparison",
):
    """
    Compare Custom CNN and ResNet18 using their evaluation results.

    Both models must be evaluated on the same test dataset.
    """

    # Load both models' evaluation results.
    custom_results = load_evaluation_results(custom_cnn_path)
    resnet_results = load_evaluation_results(resnet18_path)

    # Make sure both models were evaluated on the same number of samples.
        # Verify both models evaluated the same number of samples.
    if (
        custom_results["number_of_samples"]
        != resnet_results["number_of_samples"]
    ):
        raise ValueError(
            "The models were evaluated on different numbers "
            "of samples. Use the same test dataset."
        )

    # Verify both models evaluated the exact same test images.
    if "sample_ids" not in custom_results or "sample_ids" not in resnet_results:
        raise ValueError(
            "Sample IDs are missing. Re-run evaluation for both models."
        )

    if custom_results["sample_ids"] != resnet_results["sample_ids"]:
        raise ValueError(
            "The models were evaluated on different test samples."
        )

    # Verify both models used the same class ordering.
    if "class_labels" not in custom_results or "class_labels" not in resnet_results:
        raise ValueError(
            "Class labels are missing from evaluation results."
        )

    if custom_results["class_labels"] != resnet_results["class_labels"]:
        raise ValueError(
            "The models used different class ordering."
        )

    # Verify the number of classes is consistent.
    if (
        custom_results["number_of_classes"]
        != resnet_results["number_of_classes"]
    ):
        raise ValueError(
            "The models used different numbers of classes."
        )

    # Collect the metrics for comparison.
    comparison = {}

    for metric, display_name in METRICS.items():
        custom_score = custom_results[metric]
        resnet_score = resnet_results[metric]

        if not (
            0 <= custom_score <= 1
            and 0 <= resnet_score <= 1
        ):
            raise ValueError(
                f"{display_name} must be between 0 and 1."
            )

        difference = resnet_score - custom_score

        if difference > 0:
            winner = "ResNet18"
        elif difference < 0:
            winner = "Custom CNN"
        else:
            winner = "Tie"

        comparison[metric] = {
            "custom_cnn": custom_score,
            "resnet18": resnet_score,
            "difference": difference,
            "winner": winner,
        }

    # Create output directory.
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save comparison results as JSON.
    summary = {
        "number_of_samples": custom_results["number_of_samples"],
        "number_of_classes": custom_results["number_of_classes"],
        "metrics": comparison,
    }

    json_path = output_path / "model_comparison.json"

    with open(json_path, "w") as file:
        json.dump(summary, file, indent=4)

    # Generate a model comparison chart.
    metric_names = list(METRICS.values())
    custom_scores = [
        comparison[metric]["custom_cnn"]
        for metric in METRICS
    ]
    resnet_scores = [
        comparison[metric]["resnet18"]
        for metric in METRICS
    ]

    positions = list(range(len(metric_names)))
    bar_width = 0.35

    figure, axis = plt.subplots(figsize=(10, 6))

    axis.bar(
        [position - bar_width / 2 for position in positions],
        custom_scores,
        bar_width,
        label="Custom CNN",
    )

    axis.bar(
        [position + bar_width / 2 for position in positions],
        resnet_scores,
        bar_width,
        label="ResNet18",
    )

    axis.set_title("Custom CNN vs. ResNet18")
    axis.set_ylabel("Score")
    axis.set_xlabel("Evaluation Metric")
    axis.set_xticks(positions)
    axis.set_xticklabels(metric_names)
    axis.set_ylim(0, 1.05)
    axis.legend()
    axis.grid(axis="y", alpha=0.3)

    figure.tight_layout()

    chart_path = output_path / "model_comparison.png"
    figure.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(figure)

    # Print comparison summary.
    print("\nMODEL COMPARISON")
    print("-" * 50)
    print(
        f"Test samples: {custom_results['number_of_samples']}"
    )

    for metric, display_name in METRICS.items():
        values = comparison[metric]

        print(f"\n{display_name}")
        print(f"  Custom CNN: {values['custom_cnn']:.4f}")
        print(f"  ResNet18:   {values['resnet18']:.4f}")
        print(f"  Better result: {values['winner']}")

    print("\nFiles saved in:", output_path)
    print("- model_comparison.json")
    print("- model_comparison.png")

    return summary
