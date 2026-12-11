
from pathlib import Path
import csv
import json

import matplotlib.pyplot as plt


def evaluate_classification(
    y_true,
    y_pred,
    sample_ids=None,
    output_dir="results",
    classes=None,
    confidences=None,
):
    """
    Evaluate a classification model.

    Parameters
    ----------
    y_true : list
        Ground-truth labels.

    y_pred : list
        Predicted labels.

    sample_ids : list, optional
        Filenames or identifiers for each sample.

    output_dir : str or Path
        Directory for evaluation outputs.

    classes : list, optional
        Complete official class list. If omitted, classes are
        discovered dynamically from true and predicted labels.

    confidences : list, optional
        Confidence score for each prediction, between 0 and 1.

    Returns
    -------
    dict
        Classification metrics, per-class metrics, and confusion matrix.
    """

    y_true = [str(label) for label in y_true]
    y_pred = [str(label) for label in y_pred]

    if not y_true:
        raise ValueError("The evaluation dataset is empty.")

    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")

    if sample_ids is None:
        sample_ids = [
            f"sample_{i + 1}" for i in range(len(y_true))
        ]

    if len(sample_ids) != len(y_true):
        raise ValueError("sample_ids must have the same length as labels.")

    sample_ids = [str(item) for item in sample_ids]

    if confidences is not None:
        if len(confidences) != len(y_true):
            raise ValueError("confidences must have the same length as labels.")

        for confidence in confidences:
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not 0 <= confidence <= 1
            ):
                raise ValueError(
                    "Every confidence must be a number between 0 and 1."
                )

    # Determine the class labels dynamically.
    if classes is None:
        classes = sorted(set(y_true) | set(y_pred))
    else:
        classes = [str(label) for label in classes]

        if len(classes) != len(set(classes)):
            raise ValueError("Class labels must be unique.")

        unknown_labels = (
            set(y_true) | set(y_pred)
        ) - set(classes)

        if unknown_labels:
            raise ValueError(
                f"Labels not present in the supplied class list: "
                f"{sorted(unknown_labels)}"
            )

    if not classes:
        raise ValueError("At least one class is required.")

    class_to_index = {
        label: index for index, label in enumerate(classes)
    }

    num_classes = len(classes)

    # Build confusion matrix.
    # Rows = actual labels; columns = predicted labels.
    confusion = [
        [0 for _ in range(num_classes)]
        for _ in range(num_classes)
    ]

    for actual, predicted in zip(y_true, y_pred):
        confusion[class_to_index[actual]][
            class_to_index[predicted]
        ] += 1

    # Calculate per-class metrics.
    class_metrics = {}

    for index, label in enumerate(classes):
        true_positive = confusion[index][index]

        false_positive = sum(
            confusion[row][index]
            for row in range(num_classes)
            if row != index
        )

        false_negative = sum(
            confusion[index][column]
            for column in range(num_classes)
            if column != index
        )

        support = sum(confusion[index])

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0.0
        )

        recall = (
            true_positive / support
            if support else 0.0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        class_metrics[label] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }

    # Calculate accuracy.
    correct = sum(
        actual == predicted
        for actual, predicted in zip(y_true, y_pred)
    )

    accuracy = correct / len(y_true)

    # Calculate macro metrics over classes represented in the test set.
    supported_classes = [
        metrics
        for metrics in class_metrics.values()
        if metrics["support"] > 0
    ]

    macro_precision = sum(
        item["precision"] for item in supported_classes
    ) / len(supported_classes)

    macro_recall = sum(
        item["recall"] for item in supported_classes
    ) / len(supported_classes)

    macro_f1 = sum(
        item["f1_score"] for item in supported_classes
    ) / len(supported_classes)

    # Calculate support-weighted metrics.
    total_support = len(y_true)

    weighted_precision = sum(
        item["precision"] * item["support"]
        for item in class_metrics.values()
    ) / total_support

    weighted_recall = sum(
        item["recall"] * item["support"]
        for item in class_metrics.values()
    ) / total_support

    weighted_f1 = sum(
        item["f1_score"] * item["support"]
        for item in class_metrics.values()
    ) / total_support

    # Normalize confusion matrix by actual class support.
    normalized_confusion = []

    for row in confusion:
        support = sum(row)

        normalized_confusion.append([
            value / support if support else 0.0
            for value in row
        ])

    results = {
        "number_of_samples": len(y_true),
        "sample_ids": sample_ids,
        "number_of_classes": num_classes,
        "number_of_classes_in_test": len(supported_classes),
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1_score": macro_f1,
        "weighted_precision": weighted_precision,
        "weighted_recall": weighted_recall,
        "weighted_f1_score": weighted_f1,
        "class_metrics": class_metrics,
        "class_labels": classes,
        "confusion_matrix": confusion,
        "normalized_confusion_matrix": normalized_confusion,
    }

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save numerical metrics.
    with open(output_path / "evaluation_metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    # Plot raw confusion matrix.
    figure_size = max(10, num_classes * 0.3)

    figure, axis = plt.subplots(
        figsize=(figure_size, figure_size)
    )

    image = axis.imshow(confusion, cmap="Blues")
    figure.colorbar(image, ax=axis)

    axis.set_title("Confusion Matrix")
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("True Label")

    axis.set_xticks(range(num_classes))
    axis.set_yticks(range(num_classes))

    axis.set_xticklabels(classes, rotation=90, fontsize=7)
    axis.set_yticklabels(classes, fontsize=7)

    figure.tight_layout()
    figure.savefig(
        output_path / "confusion_matrix.png",
        dpi=200,
    )
    plt.close(figure)

    # Plot normalized confusion matrix.
    figure, axis = plt.subplots(
        figsize=(figure_size, figure_size)
    )

    image = axis.imshow(
        normalized_confusion,
        cmap="Blues",
        vmin=0,
        vmax=1,
    )

    figure.colorbar(image, ax=axis)

    axis.set_title("Normalized Confusion Matrix")
    axis.set_xlabel("Predicted Label")
    axis.set_ylabel("True Label")

    axis.set_xticks(range(num_classes))
    axis.set_yticks(range(num_classes))

    axis.set_xticklabels(classes, rotation=90, fontsize=7)
    axis.set_yticklabels(classes, fontsize=7)

    figure.tight_layout()
    figure.savefig(
        output_path / "normalized_confusion_matrix.png",
        dpi=200,
    )
    plt.close(figure)

    # Save misclassified examples, including confidence when available.
    errors_path = output_path / "misclassified_examples.csv"

    with open(errors_path, "w", newline="") as file:
        writer = csv.writer(file)

        header = [
            "sample_id",
            "true_label",
            "predicted_label",
        ]

        if confidences is not None:
            header.append("confidence")

        writer.writerow(header)

        for index, (sample_id, actual, predicted) in enumerate(
            zip(sample_ids, y_true, y_pred)
        ):
            if actual != predicted:
                row = [sample_id, actual, predicted]

                if confidences is not None:
                    row.append(confidences[index])

                writer.writerow(row)

    # Print evaluation summary.
    print("\nEVALUATION RESULTS")
    print("-" * 45)
    print(f"Samples evaluated: {len(y_true)}")
    print(f"Total classes: {num_classes}")
    print(f"Classes represented in test set: {len(supported_classes)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro precision: {macro_precision:.4f}")
    print(f"Macro recall: {macro_recall:.4f}")
    print(f"Macro F1-score: {macro_f1:.4f}")
    print(f"Weighted precision: {weighted_precision:.4f}")
    print(f"Weighted recall: {weighted_recall:.4f}")
    print(f"Weighted F1-score: {weighted_f1:.4f}")

    print("\nFiles saved in:", output_path)
    print("- evaluation_metrics.json")
    print("- confusion_matrix.png")
    print("- normalized_confusion_matrix.png")
    print("- misclassified_examples.csv")

    return results
