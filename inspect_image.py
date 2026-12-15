
import cv2
import matplotlib.pyplot as plt
from pathlib import Path

image_dir = Path("project4_data/01_raw_pairs")

image_paths = sorted(
    path for path in image_dir.rglob("*")
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
)

if not image_paths:
    raise FileNotFoundError("No images found.")

image_path = image_paths[0]

image = cv2.imread(str(image_path))

if image is None:
    raise ValueError(f"Could not load {image_path}")

image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

print("Inspecting:", image_path)
print("Dimensions:", image.shape)

plt.figure(figsize=(12, 14))
plt.imshow(image)
plt.title(f"Image Inspection: {image_path.name}")
plt.axis("off")
plt.tight_layout()
plt.show()
