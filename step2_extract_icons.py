import os
import glob
import cv2
import pandas as pd

from spotit_extract import extract_icons

RAW_DIR = "project4_data/01_raw_pairs"
CARDS_DIR = "project4_data/02_cleaned_cards"
UNSORTED_DIR = "project4_data/03_icon_crops_by_class/_unsorted"


def run_extraction():
    """Builds the dataset crops. The extraction itself lives in spotit_extract.py,
    which inference uses too, so training and inference crops are made the same way."""
    os.makedirs(CARDS_DIR, exist_ok=True)
    os.makedirs(UNSORTED_DIR, exist_ok=True)

    image_paths = sorted(glob.glob(os.path.join(RAW_DIR, "*.jpg")))

    # Skip photos that already have crops (sorted into a class folder or still in
    # _unsorted), so adding new photos never re-dumps already-labeled crops.
    existing_crops = glob.glob(os.path.join(os.path.dirname(UNSORTED_DIR), "*", "*.png"))
    done_stems = {"_".join(os.path.basename(p).split("_")[:2]) for p in existing_crops}

    # Keep manifest rows for photos that are skipped this run
    manifest_path = "project4_data/extracted_crops_manifest.csv"
    manifest = []
    if os.path.exists(manifest_path):
        old = pd.read_csv(manifest_path)
        manifest = old[old["source_id"].str[:-4].isin(done_stems)].to_dict("records")

    skipped = 0
    for img_path in image_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        if stem in done_stems:
            skipped += 1
            continue
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: could not read {img_path}")
            continue
        print(f"Extracting {stem}.jpg")

        cards, icons = extract_icons(img, stem)
        if len(cards) != 2:
            print(f"Check {stem}.jpg: found {len(cards)} cards instead of 2")

        for card in cards:
            cv2.imwrite(os.path.join(CARDS_DIR, f"{stem}_card{card['card_idx']}.png"), card["card_image"])

        for icon in icons:
            crop_name = f"{icon['crop_id']}.png"
            cv2.imwrite(os.path.join(UNSORTED_DIR, crop_name), icon["crop_bgr"])
            x1, y1, x2, y2 = icon["bbox"]
            manifest.append({
                "crop_file": crop_name,
                "source_id": f"{stem}.jpg",
                "card_idx": icon["card_idx"],
                "bbox_x1": x1, "bbox_y1": y1, "bbox_x2": x2, "bbox_y2": y2,
            })

    pd.DataFrame(manifest).to_csv(manifest_path, index=False)
    new = len(manifest) - sum(1 for m in manifest if m["source_id"][:-4] in done_stems)
    print(f"Done! Skipped {skipped} already-extracted photos; saved {new} new icon crops to {UNSORTED_DIR}/")


if __name__ == "__main__":
    run_extraction()
