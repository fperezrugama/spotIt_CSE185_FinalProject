import os
import glob
import cv2
import numpy as np
import pandas as pd

RAW_DIR = "project4_data/01_raw_pairs"
CARDS_DIR = "project4_data/02_cleaned_cards"
UNSORTED_DIR = "project4_data/03_icon_crops_by_class/_unsorted"
TARGET_SIZE = 224


def pad_to_square(img_bgr: np.ndarray, pad_color=(255, 255, 255)) -> np.ndarray:
    """Pads an image to a 1:1 square without distorting its aspect ratio."""
    h, w = img_bgr.shape[:2]
    size = max(h, w)
    top = (size - h) // 2
    bottom = size - h - top
    left = (size - w) // 2
    right = size - w - left
    return cv2.copyMakeBorder(
        img_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color
    )


def run_extraction():
    os.makedirs(CARDS_DIR, exist_ok=True)
    os.makedirs(UNSORTED_DIR, exist_ok=True)

    image_paths = sorted(glob.glob(os.path.join(RAW_DIR, "*.jpg")))
    manifest = []

    for img_path in image_paths:
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: could not read {img_path}")
            continue

        h, w = img.shape[:2]
        stem = os.path.splitext(os.path.basename(img_path))[0]

        # 1. Segment white card disks. The table is light wood, so brightness alone
        #    can't separate it from the cards; instead keep pixels that are bright
        #    AND unsaturated (white), since the wood is yellow/orange.
        #    Work at 1/4 resolution for speed; results are scaled back up.
        scale = 4
        small = cv2.resize(img, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
        white = ((sat < 60) & (hsv[:, :, 2] > 120)).astype(np.uint8) * 255
        white = cv2.morphologyEx(
            white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )
        # Fill the holes left by icons so each card is a solid disk
        contours, _ = cv2.findContours(white, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(white)
        cv2.drawContours(filled, contours, -1, 255, thickness=-1)

        # 2. Distance transform: each card's center is the point farthest from
        #    any non-card pixel, and that distance is its radius. This still
        #    works when the two cards touch and merge into one blob.
        dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
        min_radius = 0.10 * min(small.shape[:2])
        valid_cards = []
        for _ in range(2):
            _, r, _, (px, py) = cv2.minMaxLoc(dist)
            if r < min_radius:
                break
            valid_cards.append((px * scale, py * scale, r * scale))
            # Suppress this card so the next peak comes from the other card
            cv2.circle(dist, (px, py), int(r * 1.5), 0, -1)

        if len(valid_cards) != 2:
            print(f"Check {stem}.jpg: found {len(valid_cards)} cards instead of 2")

        # 3. Mask each card and crop individual icons
        for card_idx, (cx, cy, radius) in enumerate(valid_cards):
            cx, cy, radius = int(cx), int(cy), int(radius * 0.97)

            card_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.circle(card_mask, (cx, cy), radius, 255, -1)

            card_clean = img.copy()
            card_clean[card_mask == 0] = (255, 255, 255)

            x1, y1 = max(0, cx - radius), max(0, cy - radius)
            x2, y2 = min(w, cx + radius), min(h, cy + radius)
            crop_card = card_clean[y1:y2, x1:x2]
            crop_mask = card_mask[y1:y2, x1:x2]

            cv2.imwrite(os.path.join(CARDS_DIR, f"{stem}_card{card_idx}.png"), crop_card)

            # Locate icons: pixels clearly darker than the local card background
            # (lighting is uneven, so compare to a smoothed background estimate
            # instead of a fixed cutoff) or clearly colorful.
            gray_card = cv2.cvtColor(crop_card, cv2.COLOR_BGR2GRAY)
            bg = cv2.morphologyEx(
                gray_card, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (101, 101))
            )
            bg = cv2.GaussianBlur(bg, (0, 0), 25)
            sat_card = cv2.cvtColor(crop_card, cv2.COLOR_BGR2HSV)[:, :, 1]
            icon_bin = (((bg.astype(np.int16) - gray_card) > 30) | (sat_card > 60)).astype(np.uint8) * 255
            icon_bin = cv2.morphologyEx(icon_bin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

            # Shrink the disk a bit more so the shadow along the card edge is ignored
            inner_mask = np.zeros_like(crop_mask)
            cv2.circle(inner_mask, (cx - x1, cy - y1), int(radius * 0.95), 255, -1)
            icon_bin = cv2.bitwise_and(icon_bin, inner_mask)

            # Dilate slightly so disconnected parts (like ? and ! dots) stay together
            dilated = cv2.dilate(
                icon_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1
            )
            icon_cnts, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            ch, cw = crop_card.shape[:2]
            icon_id = 0
            for ic in icon_cnts:
                i_area = cv2.contourArea(ic)
                if not (0.002 * ch * cw <= i_area <= 0.25 * ch * cw):
                    continue
                ix, iy, iw, ih = cv2.boundingRect(ic)
                pad = int(0.15 * max(iw, ih))
                px1, py1 = max(0, ix - pad), max(0, iy - pad)
                px2, py2 = min(cw, ix + iw + pad), min(ch, iy + ih + pad)

                icon_patch = crop_card[py1:py2, px1:px2]
                icon_square = pad_to_square(icon_patch)
                icon_resized = cv2.resize(
                    icon_square, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA
                )

                crop_name = f"{stem}_c{card_idx}_i{icon_id}.png"
                cv2.imwrite(os.path.join(UNSORTED_DIR, crop_name), icon_resized)
                manifest.append({
                    "crop_file": crop_name,
                    "source_id": f"{stem}.jpg",
                    "card_idx": card_idx
                })
                icon_id += 1

    pd.DataFrame(manifest).to_csv("project4_data/extracted_crops_manifest.csv", index=False)
    print(f"Done! Saved {len(os.listdir(CARDS_DIR))} cleaned cards and {len(manifest)} icon crops.")


if __name__ == "__main__":
    run_extraction()