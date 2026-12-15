
from pathlib import Path
import cv2

# Folder containing the Spot It! photographs
image_folder = Path("project4_data/01_raw_pairs")

# Find all JPG images
image_files = sorted(image_folder.glob("*.jpg"))

print("Total images:", len(image_files))
print("\nIMAGE INFORMATION")
print("-" * 50)

for image_path in image_files:
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"{image_path.name}: Could not read image")
        continue

    height, width, channels = image.shape

    print(f"Filename: {image_path.name}")
    print(f"Dimensions: {width} x {height}")
    print(f"Channels: {channels}")
    print("-" * 50)
