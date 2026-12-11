
from pathlib import Path
import math

import cv2
import matplotlib.pyplot as plt


SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(image_dir):
    """
    Find all supported image files in a folder and its subfolders.

    This automatically includes new images added later.
    """
    image_dir = Path(image_dir)

    if not image_dir.exists():
        raise FileNotFoundError(
            f"Image directory does not exist: {image_dir}"
        )

    image_paths = sorted(
        path
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS
    )

    if not image_paths:
        raise ValueError(f"No images found in {image_dir}")

    return image_paths


def create_dataset_contact_sheets(
    image_dir="project4_data/01_raw_pairs",
    output_dir="results/visualizations",
    images_per_page=12,
    thumbnail_size=(320, 320),
):
    """
    Create contact sheets displaying dataset images.

    Automatically creates additional pages when the dataset grows.
    """
    if images_per_page < 1:
        raise ValueError("images_per_page must be at least 1.")

    image_paths = find_images(image_dir)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_pages = math.ceil(len(image_paths) / images_per_page)
    saved_files = []
    readable_count = 0

    for page_number in range(total_pages):
        start = page_number * images_per_page
        end = start + images_per_page
        page_paths = image_paths[start:end]

        columns = 3
        rows = math.ceil(len(page_paths) / columns)

        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=(15, 5 * rows),
        )

        axes = axes.flatten()

        for axis, image_path in zip(axes, page_paths):
            image = cv2.imread(str(image_path))

            if image is None:
                axis.set_title(f"{image_path.name}\nUnreadable image")
                axis.axis("off")
                continue

            # OpenCV reads images in BGR format.
            # Matplotlib expects RGB format.
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            height, width = image.shape[:2]

            # Resize while preserving the original aspect ratio.
            scale = min(
                thumbnail_size[0] / width,
                thumbnail_size[1] / height,
            )

            new_width = max(1, int(width * scale))
            new_height = max(1, int(height * scale))

            image = cv2.resize(
                image,
                (new_width, new_height),
            )

            axis.imshow(image)
            axis.set_title(
                f"{image_path.name}\n{width} x {height}"
            )
            axis.axis("off")

            readable_count += 1

        # Hide unused spaces on the final page.
        for axis in axes[len(page_paths):]:
            axis.axis("off")

        figure.suptitle(
            f"Dataset Images - Page {page_number + 1} of {total_pages}",
            fontsize=16,
        )

        figure.tight_layout()

        output_file = (
            output_dir / f"dataset_contact_sheet_{page_number + 1}.png"
        )

        figure.savefig(output_file, dpi=150, bbox_inches="tight")
        plt.close(figure)

        saved_files.append(output_file)

    print("\nDATASET VISUALIZATION")
    print("-" * 40)
    print(f"Images discovered: {len(image_paths)}")
    print(f"Images readable: {readable_count}")
    print(f"Contact sheet pages: {total_pages}")

    for file_path in saved_files:
        print(f"Saved: {file_path}")

    return saved_files



def plot_image_dimensions(
    image_dir="project4_data/01_raw_pairs",
    output_dir="results/visualizations",
):
    """
    Create a chart comparing the width and height of each image.
    Automatically includes newly added images.
    """
    image_paths = find_images(image_dir)

    dimensions = []

    for image_path in image_paths:
        image = cv2.imread(str(image_path))

        if image is None:
            continue

        height, width = image.shape[:2]
        dimensions.append((image_path.name, width, height))

    if not dimensions:
        raise ValueError("No readable images were found.")

    names = [item[0] for item in dimensions]
    widths = [item[1] for item in dimensions]
    heights = [item[2] for item in dimensions]

    figure, axis = plt.subplots(figsize=(14, 6))

    positions = list(range(len(names)))
    bar_width = 0.4

    axis.bar(
        [position - bar_width / 2 for position in positions],
        widths,
        bar_width,
        label="Width",
    )

    axis.bar(
        [position + bar_width / 2 for position in positions],
        heights,
        bar_width,
        label="Height",
    )

    axis.set_title("Image Dimensions in Dataset")
    axis.set_xlabel("Image Filename")
    axis.set_ylabel("Pixels")
    axis.set_xticks(positions)
    axis.set_xticklabels(names, rotation=60, ha="right")
    axis.legend()

    figure.tight_layout()

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "image_dimensions.png"

    figure.savefig(output_file, dpi=150, bbox_inches="tight")
    plt.close(figure)

    print(f"\nDimension chart saved: {output_file}")

    return output_file
