import os
import pandas as pd
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()

raw_dir = "project4_data/01_raw_pairs"
gt_path = os.path.join(raw_dir, "ground_truth.csv")

# 1. Convert any .HEIC / .heic / .JPG / .jpeg files to lowercase .jpg
converted = 0
for fname in sorted(os.listdir(raw_dir)):
    stem, ext = os.path.splitext(fname)
    if ext.lower() in {".heic", ".jpg", ".jpeg", ".png"} and ext != ".jpg":
        old_path = os.path.join(raw_dir, fname)
        new_path = os.path.join(raw_dir, f"{stem}.jpg")
        with Image.open(old_path) as img:
            img = ImageOps.exif_transpose(img)
            img.convert("RGB").save(new_path, "JPEG", quality=95)
        if old_path != new_path:
            os.remove(old_path)
        converted += 1

print(f"Converted {converted} images to .jpg")

# 2. Verify every row in ground_truth.csv matches an actual .jpg file on disk
gt = pd.read_csv(gt_path)
jpg_files = {f for f in os.listdir(raw_dir) if f.endswith(".jpg")}
missing_files = set(gt["ID"]) - jpg_files
extra_files = jpg_files - set(gt["ID"])

print(f"Total .jpg files found: {len(jpg_files)} | Rows in ground_truth.csv: {len(gt)}")
print(f"Missing from folder: {missing_files if missing_files else 'None'}")
print(f"Unlabeled in folder: {extra_files if extra_files else 'None'}")