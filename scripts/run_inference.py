"""Run the complete Spot It! prediction pipeline on an image directory."""

import argparse
import csv
from pathlib import Path

from spotit.inference import load_inference_model, predict_image
from spotit.highlight import highlight_shared_symbols


SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict shared Spot It symbols from card photographs."
    )
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("Ghattora_Herrera_Rugama.csv"),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "results/resnet18-se4c6ex3/resnet18-layer4.best.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/submission_predictions"),
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="auto",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.input_dir.is_dir():
        raise NotADirectoryError(
            f"Input directory not found: {args.input_dir}"
        )

    image_paths = sorted(
        path for path in args.input_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        raise ValueError(
            f"No supported images found in {args.input_dir}"
        )

    print("Loading trained model...")
    model, class_mapping, transform, device = load_inference_model(
        args.checkpoint,
        args.device,
    )
    print(f"Model loaded on: {device}")
    print(f"Images found: {len(image_paths)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    failures = []

    for image_path in image_paths:
        print(f"\nProcessing: {image_path.name}")

        try:
            result = predict_image(
                image_path,
                model,
                class_mapping,
                transform,
                device,
            )

            best_match = result["best_match"]

            if best_match is None:
                rows.append({
                    "ID": image_path.name,
                    "Class": "",
                })
                failures.append(
                    (image_path.name, "No shared symbol detected")
                )
                print("  No shared symbol found.")
                continue

            predicted_label = best_match["label"]

            # Highlight only the selected best shared symbol.
            selected_match = {
                "is_match_found": True,
                "shared_symbols": [best_match["symbol"]],
            }

            highlighted_path = highlight_shared_symbols(
                image_path,
                selected_match,
                output_dir=args.output_dir,
            )

            rows.append({
                "ID": image_path.name,
                "Class": predicted_label,
            })

            print(f"  Prediction: {predicted_label}")
            print(f"  Highlighted image: {highlighted_path}")

        except Exception as exc:
            rows.append({
                "ID": image_path.name,
                "Class": "",
            })
            failures.append((image_path.name, str(exc)))
            print(f"  ERROR: {exc}")

    with args.output_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["ID", "Class"],
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 55)
    print("INFERENCE COMPLETE")
    print("=" * 55)
    print(f"Images processed: {len(rows)}")
    print(f"Successful predictions: {len(rows) - len(failures)}")
    print(f"Failures: {len(failures)}")
    print(f"Submission CSV: {args.output_csv}")
    print(f"Highlighted images: {args.output_dir}")

    if failures:
        print("\nImages requiring attention:")
        for filename, reason in failures:
            print(f"  {filename}: {reason}")
        print("\nWARNING: Failed predictions have blank Class values.")


if __name__ == "__main__":
    main()
