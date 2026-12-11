
from pathlib import Path

import cv2


def highlight_shared_symbols(
    original_image_path,
    matching_results,
    output_dir="results/predictions",
    box_thickness=4,
):
    """
    Highlight shared symbols on the original Spot It! photograph.

    Parameters
    ----------
    original_image_path : str or Path
        Path to the original photograph containing both cards.

    matching_results : dict
        Output returned by find_shared_symbols() in prediction.py.

    output_dir : str or Path
        Folder where the annotated photograph will be saved.

    box_thickness : int
        Thickness of the bounding boxes.

    Returns
    -------
    Path
        Path to the saved annotated photograph.
    """

    original_image_path = Path(original_image_path)

    if not original_image_path.exists():
        raise FileNotFoundError(
            f"Original image not found: {original_image_path}"
        )

    if not isinstance(matching_results, dict):
        raise TypeError("matching_results must be a dictionary.")

    if not matching_results.get("is_match_found", False):
        raise ValueError(
            "No shared symbols were found to highlight."
        )

    if (
        isinstance(box_thickness, bool)
        or not isinstance(box_thickness, int)
        or box_thickness <= 0
    ):
        raise ValueError("box_thickness must be a positive integer.")

    # Load the original photograph.
    image = cv2.imread(str(original_image_path))

    if image is None:
        raise ValueError(
            f"Could not read image: {original_image_path}"
        )

    # Work on a copy so the original image remains unchanged.
    highlighted_image = image.copy()

    image_height, image_width = highlighted_image.shape[:2]

    # Colors are in OpenCV's BGR format.
    colors = {
        "A": (0, 200, 0),
        "B": (255, 140, 0),
    }

    highlighted_count = 0

    # Process every shared symbol.
    for symbol in matching_results["shared_symbols"]:
        label = symbol["label"]

        detections = (
            ("A", symbol["card_a_detections"]),
            ("B", symbol["card_b_detections"]),
        )

        for card_id, card_detections in detections:
            for detection in card_detections:
                bbox = detection.get("bbox")

                if bbox is None:
                    continue

                if len(bbox) != 4:
                    raise ValueError(
                        f"Invalid bounding box for {label}: {bbox}"
                    )

                x1, y1, x2, y2 = [
                    round(float(value)) for value in bbox
                ]

                # Keep coordinates inside the photograph.
                x1 = max(0, min(x1, image_width - 1))
                x2 = max(0, min(x2, image_width - 1))
                y1 = max(0, min(y1, image_height - 1))
                y2 = max(0, min(y2, image_height - 1))

                if x2 <= x1 or y2 <= y1:
                    continue

                color = colors[card_id]

                # Draw the bounding box.
                cv2.rectangle(
                    highlighted_image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    box_thickness,
                )

                # Include card identity and symbol name.
                text = f"Card {card_id}: {label}"

                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.8
                text_thickness = 2

                (text_width, text_height), baseline = (
                    cv2.getTextSize(
                        text,
                        font,
                        font_scale,
                        text_thickness,
                    )
                )

                text_y = max(text_height + 10, y1)

                # Draw a filled background behind the label.
                cv2.rectangle(
                    highlighted_image,
                    (x1, text_y - text_height - 8),
                    (
                        min(x1 + text_width + 8, image_width - 1),
                        text_y + baseline,
                    ),
                    color,
                    -1,
                )

                cv2.putText(
                    highlighted_image,
                    text,
                    (x1 + 4, text_y - 4),
                    font,
                    font_scale,
                    (255, 255, 255),
                    text_thickness,
                    cv2.LINE_AA,
                )

                highlighted_count += 1

    if highlighted_count == 0:
        raise ValueError(
            "No valid bounding boxes were available to highlight. "
            "Check that coordinates are in original-image pixels."
        )

    # Create output directory.
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Save annotated photograph.
    output_file = (
        output_path /
        f"{original_image_path.stem}_highlighted.jpg"
    )

    success = cv2.imwrite(
        str(output_file),
        highlighted_image,
    )

    if not success:
        raise IOError(
            f"Could not save highlighted image: {output_file}"
        )

    print("\nHIGHLIGHTING RESULTS")
    print("-" * 40)
    print(f"Original image: {original_image_path}")
    print(f"Highlighted symbols: {highlighted_count}")
    print(f"Saved image: {output_file}")

    return output_file
