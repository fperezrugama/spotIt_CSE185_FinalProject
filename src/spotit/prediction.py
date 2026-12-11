
from collections import defaultdict
from numbers import Real
import math


def normalize_label(label):
    """Normalize a symbol label for reliable comparison."""

    if not isinstance(label, str) or not label.strip():
        raise ValueError("Every prediction must have a nonempty label.")

    return " ".join(label.strip().casefold().split())


def validate_prediction(prediction):
    """Validate one symbol prediction."""

    if not isinstance(prediction, dict):
        raise TypeError("Each prediction must be a dictionary.")

    required_fields = {"card_id", "label"}

    missing_fields = required_fields - prediction.keys()

    if missing_fields:
        raise ValueError(
            f"Prediction is missing fields: {sorted(missing_fields)}"
        )

    if prediction["card_id"] not in ("A", "B"):
        raise ValueError("card_id must be either 'A' or 'B'.")

    normalize_label(prediction["label"])

    confidence = prediction.get("confidence")

    if confidence is not None:
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, Real)
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            raise ValueError(
                "Confidence must be a number between 0 and 1."
            )

    bbox = prediction.get("bbox")

    if bbox is not None:
        if (
            not isinstance(bbox, (list, tuple))
            or len(bbox) != 4
        ):
            raise ValueError(
                "bbox must contain [x1, y1, x2, y2]."
            )

        if any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            for value in bbox
        ):
            raise ValueError("Bounding box coordinates must be finite numbers.")

        x1, y1, x2, y2 = bbox

        if x2 <= x1 or y2 <= y1:
            raise ValueError(
                "Bounding box must have positive width and height."
            )

    return True


def find_shared_symbols(
    predictions,
    confidence_threshold=0.0,
):
    """
    Find symbols predicted on both Spot It! cards.

    Parameters
    ----------
    predictions : list of dictionaries
        Each dictionary contains:
        card_id, label, and optionally confidence, bbox,
        and original_image.

    confidence_threshold : float
        Predictions below this confidence are ignored.
        Defaults to 0.0 so no predictions are filtered.

    Returns
    -------
    dict
        Contains predictions grouped by card and all
        shared symbol detections.
    """

    if not isinstance(predictions, (list, tuple)):
        raise TypeError("predictions must be a list or tuple.")

    if (
        isinstance(confidence_threshold, bool)
        or not isinstance(confidence_threshold, Real)
        or not math.isfinite(confidence_threshold)
        or not 0 <= confidence_threshold <= 1
    ):
        raise ValueError(
            "confidence_threshold must be between 0 and 1."
        )

    cards = {
        "A": defaultdict(list),
        "B": defaultdict(list),
    }

    accepted_predictions = []

    # Validate and group predictions by card and symbol label.
    for prediction in predictions:
        validate_prediction(prediction)

        confidence = prediction.get("confidence")

        # Keep predictions with no confidence score.
        if (
            confidence is not None
            and confidence < confidence_threshold
        ):
            continue

        label_key = normalize_label(prediction["label"])

        cards[prediction["card_id"]][label_key].append(
            prediction.copy()
        )

        accepted_predictions.append(prediction.copy())

    # Find labels that appear on both cards.
    shared_labels = sorted(
        set(cards["A"].keys()) & set(cards["B"].keys())
    )

    shared_symbols = []

    for label_key in shared_labels:
        card_a_detections = cards["A"][label_key]
        card_b_detections = cards["B"][label_key]

        shared_symbols.append({
            "label": card_a_detections[0]["label"],
            "normalized_label": label_key,
            "card_a_detections": card_a_detections,
            "card_b_detections": card_b_detections,
        })

    result = {
        "number_of_predictions": len(accepted_predictions),
        "number_of_card_a_symbols": sum(
            len(items) for items in cards["A"].values()
        ),
        "number_of_card_b_symbols": sum(
            len(items) for items in cards["B"].values()
        ),
        "shared_symbol_count": len(shared_symbols),
        "is_match_found": len(shared_symbols) > 0,
        "shared_symbols": shared_symbols,
    }

    return result


def print_shared_symbol_results(results):
    """Print a readable summary of the matching results."""

    print("\nSPOT IT! MATCHING RESULTS")
    print("-" * 40)

    print(
        "Predictions evaluated:",
        results["number_of_predictions"],
    )

    print(
        "Symbols on Card A:",
        results["number_of_card_a_symbols"],
    )

    print(
        "Symbols on Card B:",
        results["number_of_card_b_symbols"],
    )

    if results["is_match_found"]:
        print("\nShared symbols:")

        for symbol in results["shared_symbols"]:
            print(f"- {symbol['label']}")

            print(
                "  Card A occurrences:",
                len(symbol["card_a_detections"]),
            )

            print(
                "  Card B occurrences:",
                len(symbol["card_b_detections"]),
            )
    else:
        print("\nNo shared symbol was found.")

    return results
