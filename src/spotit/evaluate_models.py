
"""Evaluate trained Spot It classifiers on the fixed test split."""

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from spotit_dataset import get_spotit_transforms

from .evaluation import evaluate_classification
from .models.cnn import CustomCNN
from .models.resnet import SpotItResNet18


ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "project4_data" / "04_splits"

INPUT_SIZES = {
    "CustomCNN": 64,
    "SpotItResNet18": 224,
}

class EvaluationDataset(Dataset):
    """Dataset for evaluating models using an existing DataFrame."""

    def __init__(self, dataframe, transform=None):
        self.df = dataframe.reset_index(drop=True).copy()
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = Image.open(row["filepath"]).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = torch.tensor(
            int(row["label_idx"]),
            dtype=torch.long,
        )

        return image, label

def load_class_mapping():
    """Load the official class mapping from the dataset split."""

    mapping_path = SPLITS / "class_mapping.json"

    if not mapping_path.is_file():
        raise FileNotFoundError(
            f"Class mapping not found: {mapping_path}"
        )

    with mapping_path.open("r", encoding="utf-8") as file:
        mapping = json.load(file)

    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("Class mapping must be a non-empty dictionary.")

    expected_indices = {
        str(index) for index in range(len(mapping))
    }

    if set(mapping) != expected_indices:
        raise ValueError(
            "Class mapping indices must be consecutive starting at 0."
        )

    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Class mapping contains duplicate labels.")

    return mapping


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Evaluate trained Spot It classification models."
    )

    parser.add_argument(
        "--cnn-checkpoint",
        type=Path,
        help="Path to the trained CustomCNN checkpoint.",
    )

    parser.add_argument(
        "--resnet-checkpoint",
        type=Path,
        help="Path to a trained ResNet18 checkpoint.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "mps", "cpu"),
        default="auto",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "evaluation",
    )

    args = parser.parse_args(argv)

    if not args.cnn_checkpoint and not args.resnet_checkpoint:
        parser.error("Provide at least one model checkpoint.")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    return args


def select_device(requested):
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"

    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable.")

    if requested == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable.")

    return torch.device(requested)


def load_checkpoint(checkpoint_path, device):
    """Load checkpoint metadata and reconstruct its architecture."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    required_fields = {
        "architecture",
        "num_classes",
        "class_mapping",
        "input_shape",
        "color_mode",
        "normalization",
        "model_state_dict",
    }

    missing = required_fields - set(checkpoint)

    if missing:
        raise ValueError(
            f"Checkpoint is missing fields: {sorted(missing)}"
        )

    architecture = checkpoint["architecture"]
    num_classes = checkpoint["num_classes"]

    if architecture == "CustomCNN":
        model = CustomCNN(num_classes=num_classes)

    elif architecture == "SpotItResNet18":
        model = SpotItResNet18(
            num_classes=num_classes,
            pretrained=False,
            freeze_backbone=False,
        )

    else:
        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    if checkpoint["color_mode"] != "RGB":
        raise ValueError("Only RGB checkpoints are supported.")

    input_shape = checkpoint["input_shape"]

    if input_shape != [
        3,
        INPUT_SIZES[architecture],
        INPUT_SIZES[architecture],
    ]:
        raise ValueError(
            f"Unexpected input shape: {input_shape}"
        )

    mapping = checkpoint["class_mapping"]

    if len(mapping) != num_classes:
        raise ValueError(
            "Checkpoint class mapping does not match num_classes."
        )

    expected_indices = {
        str(index) for index in range(num_classes)
    }

    if set(mapping) != expected_indices:
        raise ValueError(
            "Checkpoint class mapping has invalid class indices."
        )

    if len(set(mapping.values())) != num_classes:
        raise ValueError(
            "Checkpoint class mapping contains duplicate labels."
        )

    official_mapping = load_class_mapping()

    if mapping != official_mapping:
        raise ValueError(
            "Checkpoint class mapping does not match "
            "the official dataset class mapping."
        )

    normalization = checkpoint["normalization"]

    if (
        normalization.get("mean") != [0.485, 0.456, 0.406]
        or normalization.get("std") != [0.229, 0.224, 0.225]
    ):
        raise ValueError(
            "Checkpoint normalization does not match the dataset transforms."
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint


@torch.inference_mode()
def predict(model, loader, device, class_mapping):
    """Generate predicted labels and confidence scores."""

    y_true = []
    y_pred = []
    confidences = []

    idx_to_class = {
        int(index): label
        for index, label in class_mapping.items()
    }

    for images, labels in loader:
        images = images.to(device)

        logits = model(images)

        probabilities = torch.softmax(logits, dim=1)

        confidence, predicted_indices = probabilities.max(dim=1)

        for actual, predicted, score in zip(
            labels.tolist(),
            predicted_indices.cpu().tolist(),
            confidence.cpu().tolist(),
        ):
            y_true.append(idx_to_class[actual])
            y_pred.append(idx_to_class[predicted])
            confidences.append(float(score))

    return y_true, y_pred, confidences


def evaluate_checkpoint(
    checkpoint_path,
    test_dataframe,
    batch_size,
    device,
    output_dir,
):
    print(f"\nLoading checkpoint: {checkpoint_path}")

    model, checkpoint = load_checkpoint(
        checkpoint_path,
        device,
    )

    architecture = checkpoint["architecture"]
    input_size = INPUT_SIZES[architecture]
    stage = checkpoint.get("stage", architecture)

    _, eval_transform = get_spotit_transforms(input_size)

    test_dataset = EvaluationDataset(
        dataframe=test_dataframe,
        transform=eval_transform,
    )

    if len(test_dataset) != len(test_dataframe):
        raise ValueError("Test dataset changed during evaluation.")

    loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    y_true, y_pred, confidences = predict(
        model,
        loader,
        device,
        checkpoint["class_mapping"],
    )

    sample_ids = test_dataframe["filepath"].astype(str).tolist()

    # Ensure test labels agree with the checkpoint's class mapping.
    expected_labels = [
        checkpoint["class_mapping"][str(index)]
        for index in test_dataframe["label_idx"].tolist()
    ]

    if y_true != expected_labels:
        raise ValueError(
            "Test labels do not agree with the checkpoint class mapping."
        )

    model_output_dir = output_dir / stage

    results = evaluate_classification(
        y_true=y_true,
        y_pred=y_pred,
        sample_ids=sample_ids,
        output_dir=model_output_dir,
        classes=[
            checkpoint["class_mapping"][str(index)]
            for index in range(checkpoint["num_classes"])
        ],
        confidences=confidences,
    )

    results["architecture"] = architecture
    results["stage"] = stage
    results["checkpoint"] = str(checkpoint_path)
    results["input_size"] = input_size
    results["device"] = str(device)

    metrics_path = model_output_dir / "evaluation_metrics.json"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    print(f"\nCompleted evaluation: {stage}")

    return results


def main(argv=None):
    args = parse_args(argv)

    device = select_device(args.device)

    test_csv = SPLITS / "test.csv"

    if not test_csv.is_file():
        raise FileNotFoundError(
            f"Test split not found: {test_csv}"
        )

    import pandas as pd

    test_dataframe = pd.read_csv(test_csv)

    if test_dataframe.empty:
        raise ValueError("The test dataset is empty.")

    required_columns = {"filepath", "label", "label_idx"}

    if not required_columns.issubset(test_dataframe.columns):
        raise ValueError("test.csv is missing required columns.")

    if test_dataframe["filepath"].duplicated().any():
        raise ValueError("test.csv contains duplicate image paths.")

    official_mapping = load_class_mapping()

    # Validate numerical class labels.
    valid_indices = {
        int(index) for index in official_mapping
    }

    if test_dataframe["label_idx"].isna().any():
        raise ValueError("test.csv contains missing label indices.")

    try:
        numeric_indices = pd.to_numeric(
            test_dataframe["label_idx"],
            errors="raise",
        )
    except (ValueError, TypeError):
        raise ValueError("test.csv contains invalid label indices.")

    if not numeric_indices.apply(
        lambda value: float(value).is_integer()
    ).all():
        raise ValueError("test.csv contains non-integer label indices.")

    test_indices = numeric_indices.astype(int)
    # Validate text labels against numerical labels.
    expected_labels = [
        official_mapping[str(index)]
        for index in test_indices
    ]

    if test_dataframe["label"].astype(str).tolist() != expected_labels:
        raise ValueError(
            "Test labels do not match their numerical class indices."
        )

    # Validate that all test images exist.
    missing_images = [
        filepath
        for filepath in test_dataframe["filepath"]
        if not Path(filepath).is_file()
    ]

    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} test images are missing. "
            f"First missing image: {missing_images[0]}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("SPOT IT! MODEL EVALUATION")
    print("-" * 45)
    print(f"Test samples: {len(test_dataframe)}")
    print(f"Device: {device}")

    checkpoints = []

    if args.cnn_checkpoint:
        checkpoints.append(args.cnn_checkpoint)

    if args.resnet_checkpoint:
        checkpoints.append(args.resnet_checkpoint)

    all_results = []

    for checkpoint_path in checkpoints:
        result = evaluate_checkpoint(
            checkpoint_path=checkpoint_path,
            test_dataframe=test_dataframe,
            batch_size=args.batch_size,
            device=device,
            output_dir=args.output_dir,
        )

        all_results.append(result)

    print("\nALL MODEL EVALUATIONS COMPLETED")
    print("-" * 45)

    for result in all_results:
        print(
            f"{result['stage']}: "
            f"accuracy={result['accuracy']:.4f}, "
            f"macro F1={result['macro_f1_score']:.4f}, "
            f"weighted F1={result['weighted_f1_score']:.4f}"
        )


if __name__ == "__main__":
    main()
