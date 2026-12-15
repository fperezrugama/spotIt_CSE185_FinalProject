"""Inference utilities for the Spot It! image-classification pipeline."""

from pathlib import Path

import cv2
import torch

from spotit_dataset import get_spotit_transforms
from spotit_extract import extract_icons

from .evaluate_models import load_checkpoint
from .prediction import find_shared_symbols


DEFAULT_CHECKPOINT = (
    Path("results/resnet18-se4c6ex3/resnet18-layer4.best.pt")
)


def select_inference_device(device="auto"):
    """Select the available inference device."""

    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            device = "mps"
        else:
            device = "cpu"

    selected = torch.device(device)

    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if selected.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is not available.")

    return selected


def load_inference_model(
    checkpoint_path=DEFAULT_CHECKPOINT,
    device="auto",
):
    """Load the trained ResNet18 model and its class mapping."""

    selected_device = select_inference_device(device)

    model, checkpoint = load_checkpoint(
        Path(checkpoint_path),
        selected_device,
    )

    class_mapping = checkpoint["class_mapping"]

    _, eval_transform = get_spotit_transforms(224)

    return model, class_mapping, eval_transform, selected_device


@torch.inference_mode()
def classify_icons(
    icons,
    model,
    class_mapping,
    eval_transform,
    device,
    batch_size=32,
):
    """Classify extracted icon crops and preserve their metadata."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if not icons:
        return []

    predictions = []

    model.eval()

    for start in range(0, len(icons), batch_size):
        batch_icons = icons[start:start + batch_size]

        batch = torch.stack([
            eval_transform(icon["crop"])
            for icon in batch_icons
        ]).to(device)

        logits = model(batch)
        probabilities = torch.softmax(logits, dim=1)

        confidences, predicted_indices = probabilities.max(dim=1)

        for icon, index, confidence in zip(
            batch_icons,
            predicted_indices.cpu().tolist(),
            confidences.cpu().tolist(),
        ):
            label = class_mapping[str(index)]

            predictions.append({
                "card_id": "A" if icon["card_idx"] == 0 else "B",
                "label": label,
                "confidence": float(confidence),
                "bbox": icon["bbox"],
                "crop_id": icon["crop_id"],
                "icon_idx": icon["icon_idx"],
            })

    return predictions


def select_best_shared_symbol(matching_results):
    """
    Select the shared symbol with the strongest pair of detections.

    The score is the minimum of the strongest confidence on Card A
    and the strongest confidence on Card B.
    """

    if not matching_results["is_match_found"]:
        return None

    candidates = []

    for symbol in matching_results["shared_symbols"]:
        confidence_a = max(
            detection["confidence"]
            for detection in symbol["card_a_detections"]
        )

        confidence_b = max(
            detection["confidence"]
            for detection in symbol["card_b_detections"]
        )

        pair_score = min(confidence_a, confidence_b)

        candidates.append((pair_score, symbol))

    candidates.sort(key=lambda item: item[0], reverse=True)

    best_score, best_symbol = candidates[0]

    return {
        "label": best_symbol["label"],
        "confidence_score": best_score,
        "symbol": best_symbol,
    }


def predict_image(
    image_path,
    model,
    class_mapping,
    eval_transform,
    device,
):
    """Extract, classify, and find the shared symbol in one photograph."""

    image_path = Path(image_path)

    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    cards, icons = extract_icons(
        image,
        stem=image_path.stem,
    )

    predictions = classify_icons(
        icons,
        model,
        class_mapping,
        eval_transform,
        device,
    )

    matching_results = find_shared_symbols(predictions)

    best_match = select_best_shared_symbol(matching_results)

    return {
        "image_path": image_path,
        "image": image,
        "cards": cards,
        "icons": icons,
        "predictions": predictions,
        "matching_results": matching_results,
        "best_match": best_match,
    }
