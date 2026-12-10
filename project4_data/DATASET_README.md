# Spot-It Dataset Documentation (Member 1: Data Preparation)

## Overview
- **Source Data:** 24 raw two-card photos collected in lab (`01_raw_pairs/`) with pair-level ground truth (`ground_truth.csv`).
- **Cleaned Cards:** 48 isolated circular cards (`02_cleaned_cards/`) segmented with an HSV white mask (low saturation, high value), which separates the white cards from the light wood table where a brightness threshold cannot. Each card's center and radius come from the peak of a distance transform, which still separates cards that touch.
- **Icon Detection:** Pixels clearly darker than a smoothed local estimate of the card background, or clearly colorful, are marked as icon; this handles uneven lighting across the card. An inner-disk mask removes the card-edge shadow, and dilation keeps multi-part icons (e.g. `?`, `!`) together.
- **Extracted Icon Crops:** 384 aspect-preserved, square-padded `224x224` RGB crops sorted across 57/57 Tier 1/2 classes (`03_icon_crops_by_class/`).

## Leakage-Free Split Summary (`04_splits/`)
Splits are made over photo groups (70/15/15), so all crops from one photo stay in one split. Some physical cards were photographed more than once; since every Spot It card has a unique set of 8 symbols, photos whose cards share an identical symbol set are merged into one group (union-find), so the same physical card never appears in two splits. Merged groups: `IMG_2176` + `IMG_2178`, `IMG_2181` + `IMG_2186`, `IMG_2184` + `IMG_2185`, `IMG_2187` + `IMG_2189` + `IMG_2190`.
- **Train (`train.csv`):** 224 crops (13 photo groups, 57 classes)
- **Validation (`val.csv`):** 48 crops (2 photo groups, 31 classes)
- **Test (`test.csv`):** 112 crops (4 photo groups, 45 classes)

## Class Distribution & Augmentation Strategy
- **Class Frequency:** Min (present) = 3, Max = 10, Mean = 6.74, Median = 7.0.
- **Zero-Count Classes (0):** `[]`
- **Low-Count Classes (1–2 crops, 0):** `[]`
- **Augmentations (`spotit_dataset.py`):** Random $0^\circ$–$360^\circ$ rotation, $0.60\times$–$1.15\times$ scale jitter, affine translation/shear, and color jitter normalized with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
