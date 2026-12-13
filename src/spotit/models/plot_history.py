"""Plot one JSON training history or compare explicitly selected runs.

Each stage has its own epoch axis. Comparisons describe the supplied runs,
including their prior training, and cannot isolate the effect of unfreezing.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def read_history(path):
    """Validate epoch records, including legacy records without rates."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON history object.")
    for field in ("architecture", "stage"):
        if not isinstance(data.get(field), str) or not data[field].strip():
            raise ValueError(f"Missing or invalid {field}.")
    rows = data.get("epochs")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty epochs list.")
    has_rates = any(isinstance(row, dict) and "learning_rate" in row for row in rows)
    previous = 0
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or type(row.get("epoch")) is not int or row["epoch"] <= previous:
            raise ValueError(f"Record {index} needs a positive, increasing integer epoch.")
        previous = row["epoch"]
        for split in ("train", "validation"):
            metrics = row.get(split)
            if not isinstance(metrics, dict):
                raise ValueError(f"Missing {split} metrics at epoch {previous}.")
            for key in ("loss", "accuracy"):
                value = metrics.get(key)
                if not number(value) or value < 0 or (key == "accuracy" and value > 1):
                    raise ValueError(f"Invalid {split} {key} at epoch {previous}.")
        if has_rates:
            if not number(row.get("learning_rate")) or row["learning_rate"] < 0:
                raise ValueError(f"Missing or invalid learning_rate at epoch {previous}.")
    if not isinstance(data.get("training", {}), dict):
        raise ValueError("Invalid training settings.")
    shape = data.get("input_shape", [])
    if not isinstance(shape, list):
        raise ValueError("Invalid input_shape.")
    return data


def comparison_fields(data):
    """Require explicit validation semantics and identical indexed classes."""
    dataset = data.get("dataset")
    if not isinstance(dataset, dict) or not isinstance(dataset.get("manifest_sha256"), dict):
        raise ValueError("Comparison requires dataset.manifest_sha256.")
    fields = {}
    for name in ("train.csv", "val.csv", "class_mapping.json"):
        digest = dataset["manifest_sha256"].get(name)
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-fA-F]{64}", digest):
            raise ValueError(f"Comparison requires a SHA-256 hash for {name}.")
        fields[name] = digest.lower()
    for key in ("train_samples", "validation_samples"):
        count = dataset.get(key)
        if type(count) is not int or count <= 0:
            raise ValueError(f"Comparison requires a positive {key} count.")
        fields[key] = count
    mapping = data.get("class_mapping")
    if not isinstance(mapping, dict) or not mapping or not all(
        isinstance(mapping.get(str(i)), str) and mapping[str(i)].strip() for i in range(len(mapping))
    ) or len(set(mapping.values())) != len(mapping):
        raise ValueError("Comparison requires a complete indexed class_mapping.")
    fields["class_mapping"] = mapping
    training = data.get("training", {})
    if training.get("validation_loss") != "cross_entropy" or training.get("selection_metric") != "validation_loss":
        raise ValueError("Comparison requires explicit cross_entropy validation loss and validation_loss selection.")
    return fields


def run_label(index, data):
    settings = data.get("training", {})
    title = f"{index}. {data['architecture']} / {data['stage']}"
    parts = []
    if data.get("input_shape"):
        parts.append(f"{data['input_shape'][-1]} px")
    if data.get("dropout") is not None:
        parts.append(f"dropout {data['dropout']}")
    for key, label in (("learning_rate", "LR"), ("weight_decay", "decay"),
                       ("label_smoothing", "smoothing"), ("batch_size", "batch"),
                       ("seed", "seed"), ("patience", "stop patience")):
        if key in settings:
            parts.append(f"{label} {settings[key]}")
    lines = [title]
    if parts:
        lines.append("  ·  ".join(parts[:5]))
    parts = parts[5:]
    if settings.get("lr_scheduler"):
        parts.append(f"plateau ×{settings.get('scheduler_factor')}, patience "
                     f"{settings.get('scheduler_patience')}, min {settings.get('min_learning_rate')}")
    if parts:
        lines.append("  ·  ".join(parts))
    return "\n".join(lines)


def save_curve(runs, metric, path):
    """Mark each stage's first minimum validation loss, even on accuracy plots."""
    comparison = len(runs) > 1
    rate = metric == "learning_rate"
    ylabel = {"accuracy": "Accuracy (%)", "loss": "Cross-entropy loss",
              "learning_rate": "Learning rate used"}[metric]
    panels = 2 if comparison and not rate else 1
    fig, axes = plt.subplots(1, panels, figsize=(12 if comparison else 10, 6 + 0.8 * len(runs)),
                             squeeze=False, layout="constrained")
    try:
        fig.suptitle(f"{ylabel} by stage epoch   •   ◆ minimum validation loss", fontsize=15)
        for panel, ax in enumerate(axes[0]):
            splits = ["train", "validation"]
            if panels == 2:
                splits = [splits[panel]]
                ax.set_title(("Training", "Validation")[panel])
            ax.set(xlabel="Epoch within stage", ylabel=ylabel)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.22)
            if metric == "accuracy":
                ax.set_ylim(0, 100)
                ax.yaxis.set_major_formatter(PercentFormatter(100))
            for index, data in enumerate(runs, 1):
                rows = data["epochs"]
                epochs = [r["epoch"] for r in rows]
                best = min(range(len(rows)), key=lambda i: rows[i]["validation"]["loss"])
                for split in ([None] if rate else splits):
                    values = [r[metric] if rate else r[split][metric] for r in rows]
                    if metric == "accuracy":
                        values = [100 * v for v in values]
                    labels = {None: "Learning rate", "train": "Training", "validation": "Validation"}
                    label = str(index) if comparison else labels[split]
                    line, = ax.plot(epochs, values, ".-", lw=2, label=label)
                    if comparison or split != "train":
                        ax.plot(epochs[best], values[best], "D", color=line.get_color(),
                                markeredgecolor="black", markersize=7)
            ax.legend(title="Run" if comparison else None, ncols=min(4, len(runs)))
        details = []
        for i, data in enumerate(runs, 1):
            best = min(data["epochs"], key=lambda r: r["validation"]["loss"])
            label = run_label(i, data).splitlines()
            label[0] += f"   |   best epoch {best['epoch']}"
            details.append("\n".join(label))
        fig.supxlabel("\n".join(details), fontsize=10, linespacing=1.5)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    finally:
        plt.close(fig)


def plot_histories(paths, output_dir):
    """Validate all inputs before producing any comparison figures."""
    if not paths:
        raise ValueError("Supply at least one history.")
    runs = []
    for path in paths:
        try:
            data = read_history(path)
            if len(paths) > 1:
                fields = comparison_fields(data)
                if not runs:
                    reference = fields
                for key, value in fields.items():
                    if value != reference[key]:
                        raise ValueError(f"Cannot compare runs with different {key}.")
            runs.append(data)
        except (ValueError, OverflowError) as error:
            raise ValueError(f"{path}: {error}") from error

    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "comparison" if len(runs) > 1 else paths[0].stem
    identity = hashlib.sha256(json.dumps(runs, sort_keys=True).encode()).hexdigest()[:10]
    metrics = ["loss", "accuracy"]
    if all("learning_rate" in run["epochs"][0] for run in runs):
        metrics.append("learning_rate")
    for metric in metrics:
        target = output_dir / f"{prefix}-{identity}-{metric}.png"
        if target.is_symlink() or any(target.exists() and target.samefile(p) for p in paths):
            raise ValueError(f"Unsafe output path: {target}")
        save_curve(runs, metric, target)
        print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("histories", type=Path, nargs="+", help="History JSON paths in run order.")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        plot_histories(args.histories, args.output_dir)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
