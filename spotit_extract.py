"""Icon extraction for Spot It photos: used for building the dataset (step 2) and at
inference time on unseen photos, so training and inference crops are made the same way.

Usage at inference:

    import cv2
    from spotit_extract import extract_icons
    from spotit_dataset import get_spotit_transforms

    img_bgr = cv2.imread("photo.jpg")
    cards, icons = extract_icons(img_bgr)
    _, eval_tf = get_spotit_transforms(224)
    batch = torch.stack([eval_tf(icon["crop"]) for icon in icons])   # (N, 3, 224, 224)

Each icon dict:
    card_idx    0 or 1: which card the icon is on
    icon_idx    index of the icon within its card
    bbox        (x1, y1, x2, y2) tight box around the icon, in ORIGINAL image pixels
    crop_box    (x1, y1, x2, y2) padded region the crop was cut from, in original pixels
    crop        224x224 RGB PIL image, ready for eval_transform
    crop_id     "<stem>_c<card_idx>_i<icon_idx>", same naming as the training crops

Each card dict: card_idx, center (x, y), radius (pixels, in original image coords).

Coordinates refer to the image as cv2.imread loads it. If you draw on it with PIL,
open it with PIL.ImageOps.exif_transpose(Image.open(path)) so phone-photo rotation
matches.

Command line, to check extraction on a photo and save a box overlay:
    python spotit_extract.py path/to/photo.jpg [more photos...]
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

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


def find_cards(img_bgr: np.ndarray, max_cards: int = 2):
    """Returns up to max_cards (cx, cy, radius) tuples in original-image pixels,
    largest card first."""
    h, w = img_bgr.shape[:2]

    # White card disks: the table is light wood, so brightness alone can't
    # separate it from the cards; keep pixels that are bright AND unsaturated.
    # Work at 1/4 resolution for speed; results are scaled back up.
    scale = 4
    small = cv2.resize(img_bgr, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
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

    # Distance transform: each card's center is the point farthest from any
    # non-card pixel, and that distance is its radius. Works even when the two
    # cards touch and merge into one blob.
    dist = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    min_radius = 0.10 * min(small.shape[:2])
    cards = []
    for _ in range(max_cards):
        _, r, _, (px, py) = cv2.minMaxLoc(dist)
        if r < min_radius:
            break
        cards.append((px * scale, py * scale, r * scale))
        # Suppress this card so the next peak comes from the other card
        cv2.circle(dist, (px, py), int(r * 1.5), 0, -1)
    return cards


def extract_icons(img_bgr: np.ndarray, stem: str = "img", max_cards: int = 2):
    """Finds the cards in a photo and crops every icon on them.

    Returns (cards, icons): see the module docstring for the dict fields.
    Each card's cleaned image (outside of the disk painted white) is returned
    as card["card_image"] (BGR numpy array).
    """
    h, w = img_bgr.shape[:2]
    cards, icons = [], []

    for card_idx, (cx, cy, radius) in enumerate(find_cards(img_bgr, max_cards)):
        cx, cy, radius = int(cx), int(cy), int(radius * 0.97)

        card_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(card_mask, (cx, cy), radius, 255, -1)
        card_clean = img_bgr.copy()
        card_clean[card_mask == 0] = (255, 255, 255)

        x1, y1 = max(0, cx - radius), max(0, cy - radius)
        x2, y2 = min(w, cx + radius), min(h, cy + radius)
        crop_card = card_clean[y1:y2, x1:x2]
        crop_mask = card_mask[y1:y2, x1:x2]
        cards.append({"card_idx": card_idx, "center": (cx, cy), "radius": radius,
                      "card_image": crop_card})

        # Icons: pixels clearly darker than the local card background (lighting
        # is uneven, so compare to a smoothed background estimate instead of a
        # fixed cutoff) or clearly colorful.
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
        icon_idx = 0
        for ic in icon_cnts:
            i_area = cv2.contourArea(ic)
            if not (0.002 * ch * cw <= i_area <= 0.25 * ch * cw):
                continue
            ix, iy, iw, ih = cv2.boundingRect(ic)
            pad = int(0.15 * max(iw, ih))
            px1, py1 = max(0, ix - pad), max(0, iy - pad)
            px2, py2 = min(cw, ix + iw + pad), min(ch, iy + ih + pad)

            icon_square = pad_to_square(crop_card[py1:py2, px1:px2])
            icon_resized = cv2.resize(
                icon_square, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA
            )
            icons.append({
                "crop_id": f"{stem}_c{card_idx}_i{icon_idx}",
                "card_idx": card_idx,
                "icon_idx": icon_idx,
                # Card-crop coords + card-crop offset = original-image coords
                "bbox": (x1 + ix, y1 + iy, x1 + ix + iw, y1 + iy + ih),
                "crop_box": (x1 + px1, y1 + py1, x1 + px2, y1 + py2),
                "crop": Image.fromarray(cv2.cvtColor(icon_resized, cv2.COLOR_BGR2RGB)),
                "crop_bgr": icon_resized,
            })
            icon_idx += 1

    return cards, icons


def draw_extraction(img_bgr: np.ndarray, cards, icons, labels=None) -> np.ndarray:
    """Overlay of card circles and icon boxes. labels: optional {crop_id: text}."""
    vis = img_bgr.copy()
    colors = [(0, 160, 255), (255, 120, 0)]  # card 0 orange, card 1 blue (BGR)
    thick = max(2, img_bgr.shape[1] // 600)
    for card in cards:
        cv2.circle(vis, card["center"], card["radius"], colors[card["card_idx"] % 2], thick)
    for icon in icons:
        x1, y1, x2, y2 = icon["bbox"]
        color = colors[icon["card_idx"] % 2]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
        text = (labels or {}).get(icon["crop_id"], f"c{icon['card_idx']}_i{icon['icon_idx']}")
        cv2.putText(vis, text, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                    thick * 0.5, color, thick)
    return vis


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    out_dir = "project4_data/05_visualizations"
    os.makedirs(out_dir, exist_ok=True)
    for path in sys.argv[1:]:
        img = cv2.imread(path)
        if img is None:
            print(f"Could not read {path}")
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        cards, icons = extract_icons(img, stem)
        print(f"{path}: {len(cards)} cards, {len(icons)} icons")
        for icon in icons:
            print(f"  {icon['crop_id']}  card={icon['card_idx']}  bbox={icon['bbox']}")
        out = os.path.join(out_dir, f"extraction_{stem}.jpg")
        cv2.imwrite(out, draw_extraction(img, cards, icons))
        print(f"  overlay saved to {out}")
