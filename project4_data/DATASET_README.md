# Spot-It Dataset Documentation (Member 1: Data Preparation)

## Overview
- **Source Data:** 37 raw photos (`01_raw_pairs/`): 24 two-card photos taken by our group in lab, with pair-level ground truth (`ground_truth.csv`), plus 13 single-card photos (`20261202_*.jpg`) from the course's shared "CSE 185 Spot It Photos" collection on Box, which add the remaining cards of the deck. All 55 physical cards of the deck are covered, and every pair of cards was checked to share exactly one labeled symbol, which validates the labels.
- **Cleaned Cards:** 61 isolated circular cards (`02_cleaned_cards/`) segmented with an HSV white mask (low saturation, high value), which separates the white cards from the light wood table where a brightness threshold cannot. Each card's center and radius come from the peak of a distance transform, which still separates cards that touch.
- **Icon Detection:** Pixels clearly darker than a smoothed local estimate of the card background, or clearly colorful, are marked as icon; this handles uneven lighting across the card. An inner-disk mask removes the card-edge shadow, and dilation keeps multi-part icons (e.g. `?`, `!`) together.
- **Extracted Icon Crops:** 488 aspect-preserved, square-padded `224x224` RGB crops sorted across 57/57 Tier 1/2 classes (`03_icon_crops_by_class/`).

## Leakage-Free Split Summary (`04_splits/`)
Splits assign whole photo groups, so all crops from one photo stay in one split. With only 32 groups, a single random shuffle left validation with few classes, so the split is chosen by searching seeded random group assignments: train must contain every class, val and test must each hold 12–20% of the crops, and the assignment with the most classes in val and test is kept. Some physical cards were photographed more than once; since every Spot It card has a unique set of 8 symbols, photos whose cards share an identical symbol set are merged into one group (union-find), so the same physical card never appears in two splits. Merged groups: `IMG_2176` + `IMG_2178`, `IMG_2181` + `IMG_2186`, `IMG_2184` + `IMG_2185`, `IMG_2187` + `IMG_2189` + `IMG_2190`.
- **Train (`train.csv`):** 296 crops (19 photo groups, 57 classes)
- **Validation (`val.csv`):** 96 crops (6 photo groups, 51 classes)
- **Test (`test.csv`):** 96 crops (7 photo groups, 53 classes)

## Class Distribution & Augmentation Strategy
- **Class Frequency:** Min (present) = 7, Max = 11, Mean = 8.56, Median = 9.0.
- **Zero-Count Classes (0):** `[]`
- **Low-Count Classes (1–2 crops, 0):** `[]`
- **Augmentations (`spotit_dataset.py`):** Random $0^\circ$–$360^\circ$ rotation, $0.60\times$–$1.15\times$ scale jitter, affine translation/shear, and color jitter normalized with ImageNet statistics (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).
