
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

# Folder containing the original images
image_folder = Path("project4_data/01_raw_pairs")

# Find all JPG images
image_files = sorted(image_folder.glob("*.jpg"))

# Create a 6-row, 4-column gallery
fig, axes = plt.subplots(6, 4, figsize=(16, 22))
axes = axes.flatten()

for i, image_path in enumerate(image_files):
    # Read image using OpenCV
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path.name}")
        axes[i].set_title("Image unavailable")
        axes[i].axis("off")
        continue

    # Convert BGR (OpenCV) to RGB (Matplotlib)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Display thumbnail
    axes[i].imshow(image)
    axes[i].set_title(image_path.name)
    axes[i].axis("off")

# Hide any unused spaces
for i in range(len(image_files), len(axes)):
    axes[i].axis("off")

plt.tight_layout()

# Save the gallery without changing the original images
output_path = Path("results/dataset_gallery.png")
output_path.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Gallery saved to: {output_path}")

plt.show()
