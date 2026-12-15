import os
import json
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms

SPLITS_DIR = "project4_data/04_splits"
VIS_DIR = "project4_data/05_visualizations"
STATS_JSON = "project4_data/dataset_summary.json"
README_MD = "project4_data/DATASET_README.md"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_visuals_and_docs():
    os.makedirs(VIS_DIR, exist_ok=True)

    with open(os.path.join(SPLITS_DIR, "class_mapping.json"), "r", encoding="utf-8") as f:
        idx_to_class = json.load(f)
    all_classes = [idx_to_class[str(i)] for i in range(len(idx_to_class))]

    # Load all three splits
    dfs = []
    for split in ["train", "val", "test"]:
        sub = pd.read_csv(os.path.join(SPLITS_DIR, f"{split}.csv"))
        sub["split"] = split
        dfs.append(sub)
    df = pd.concat(dfs, ignore_index=True)

    # 1. Stacked Class Distribution Chart (Train / Val / Test across 57 classes)
    pivot = (
        df.pivot_table(index="label", columns="split", aggfunc="size", fill_value=0)
        .reindex(index=all_classes, columns=["train", "val", "test"], fill_value=0)
    )
    ax = pivot.plot(
        kind="bar",
        stacked=True,
        figsize=(15, 5.5),
        color=["#2b6cb0", "#38a169", "#dd6b20"],
        width=0.8,
    )
    ax.set_title("Spot-It Tier 1/2 Dataset Class Distribution Across Splits (57 Classes)", fontsize=13)
    ax.set_xlabel("Icon Class Name", fontsize=11)
    ax.set_ylabel("Number of 224x224 Icon Crops", fontsize=11)
    ax.legend(title="Split")
    plt.xticks(rotation=75, ha="right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "class_distribution.png"), dpi=220)
    plt.close()

    # 2. Sample Grid (16 distinct classes from cleaned & padded crops)
    present_classes = [c for c in all_classes if pivot.loc[c].sum() > 0][:16]
    fig, axes = plt.subplots(4, 4, figsize=(8.5, 8.5))
    for ax, cls in zip(axes.flat, present_classes):
        sample_path = df[df["label"] == cls].iloc[0]["filepath"]
        ax.imshow(Image.open(sample_path))
        ax.set_title(cls, fontsize=9.5, fontweight="bold")
        ax.axis("off")
    for ax in axes.flat[len(present_classes):]:
        ax.axis("off")
    plt.suptitle("Sample Cleaned, Square-Padded & Resized Icon Crops (224x224)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "sample_grid.png"), dpi=220)
    plt.close()

    # 3. Augmentation Preview (Original + 5 random rotation/scale/lighting views)
    sample_row = df.iloc[0]
    sample_pil = Image.open(sample_row["filepath"]).convert("RGB")
    preview_aug = transforms.Compose([
        transforms.RandomRotation(degrees=(0, 360), fill=(255, 255, 255)),
        transforms.RandomAffine(
            degrees=0, translate=(0.08, 0.08), scale=(0.60, 1.15), shear=8, fill=(255, 255, 255)
        ),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.03),
    ])
    fig, axes = plt.subplots(1, 6, figsize=(13, 2.6))
    axes[0].imshow(sample_pil)
    axes[0].set_title(f"Original ({sample_row['label']})", fontsize=9)
    axes[0].axis("off")
    for i in range(1, 6):
        axes[i].imshow(preview_aug(sample_pil))
        axes[i].set_title(f"Augmented #{i}", fontsize=9)
        axes[i].axis("off")
    plt.suptitle("Spot-It Domain Augmentation (360° Rotation + Scale + Color Jitter)", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(VIS_DIR, "augmentation_preview.png"), dpi=220)
    plt.close()

    # 4. End-to-End Preprocessing Pipeline Strip (Raw Pair -> Cleaned Card -> Resized Icon)
    raw_example = "project4_data/01_raw_pairs/IMG_2174.jpg"
    card_example = "project4_data/02_cleaned_cards/IMG_2174_card0.png"
    if os.path.exists(raw_example) and os.path.exists(card_example):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
        axes[0].imshow(Image.open(raw_example))
        axes[0].set_title("1. Raw Lab Photo (IMG_2174)", fontsize=10)
        axes[1].imshow(Image.open(card_example))
        axes[1].set_title("2. Segmented & Masked Card", fontsize=10)
        axes[2].imshow(sample_pil)
        axes[2].set_title("3. Padded 224x224 Icon Crop", fontsize=10)
        for ax in axes:
            ax.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(VIS_DIR, "preprocessing_pipeline.png"), dpi=220)
        plt.close()

    # 5. Compute Summary Statistics & Write dataset_summary.json
    total_per_class = pivot.sum(axis=1)
    missing_classes = [c for c in all_classes if total_per_class[c] == 0]
    low_count_classes = [c for c in all_classes if 0 < total_per_class[c] <= 2]
    merged_groups = sorted(g for g in df["group_id"].unique() if str(g).startswith("GROUP_"))
    merged_groups_text = ", ".join(
        " + ".join(f"`IMG_{n}`" for n in g.split("_")[1:]) for g in merged_groups
    )

    # Photos hold either a pair of cards or a single card; count each kind.
    card_ids = df["filepath"].str.extract(r"([^/]+_c\d)_i\d+\.png$")[0]
    photo_of_card = card_ids.str.rsplit("_", n=1).str[0]
    cards_per_photo = card_ids.groupby(photo_of_card).nunique()
    n_pair_photos = int((cards_per_photo == 2).sum())
    n_single_photos = int((cards_per_photo == 1).sum())
    n_cards = int(card_ids.nunique())

    summary = {
        "dataset_name": "CSE 185 Spot-It Tier 1/2 Custom Lab Dataset",
        "raw_photos": int(df["source_photo"].nunique()),
        "raw_pair_photos": n_pair_photos,
        "raw_single_card_photos": n_single_photos,
        "card_images": n_cards,
        "total_labeled_icon_crops": int(len(df)),
        "total_target_classes": len(all_classes),
        "classes_present": int((total_per_class > 0).sum()),
        "missing_classes_zero_count": missing_classes,
        "low_count_classes_1_to_2": low_count_classes,
        "splits": {
            s: {
                "crops": int((df["split"] == s).sum()),
                "photo_groups": int(df[df["split"] == s]["group_id"].nunique()),
                "unique_classes": int(df[df["split"] == s]["label"].nunique()),
            }
            for s in ["train", "val", "test"]
        },
        "class_frequency": {
            "min_present": int(total_per_class[total_per_class > 0].min()),
            "max": int(total_per_class.max()),
            "mean": round(float(total_per_class.mean()), 2),
            "median": float(total_per_class.median()),
        },
        "preprocessing": {
            "card_segmentation": (
                "HSV white mask (saturation < 60, value > 120) to separate white cards from the "
                "light wood table + hole filling + distance-transform peaks for each card's "
                "center and radius (separates cards that touch)"
            ),
            "icon_extraction": (
                "Pixels darker than a smoothed local card-background estimate (> 30 gray levels) "
                "or saturated (> 60), inner-disk mask to drop the card-edge shadow, morphological "
                "dilation to merge icon parts, aspect-preserving white square padding"
            ),
            "output_resolution": "224x224 RGB",
            "normalization_mean": IMAGENET_MEAN,
            "normalization_std": IMAGENET_STD,
        },
        "split_strategy": (
            "Whole photo groups assigned to train/val/test; photos that show the same physical "
            "card (identical 8-symbol set) are merged into one group via union-find. Among "
            "200k seeded random group assignments with train covering all classes and val/test "
            "each 12-20% of crops, the one maximizing val/test class coverage is kept"
        ),
        "merged_photo_groups": merged_groups,
    }

    with open(STATS_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 6. Write Markdown Dataset Documentation for Team & Gradescope Zip
    readme_text = f"""# Spot-It Dataset Documentation (Member 1: Data Preparation)

## Overview
- **Source Data:** {summary['raw_photos']} raw photos (`01_raw_pairs/`): {n_pair_photos} two-card photos taken by our group in lab, with pair-level ground truth (`ground_truth.csv`), plus {n_single_photos} single-card photos (`20261202_*.jpg`) from the course's shared "CSE 185 Spot It Photos" collection on Box, which add the remaining cards of the deck. All 55 physical cards of the deck are covered, and every pair of cards was checked to share exactly one labeled symbol, which validates the labels.
- **Cleaned Cards:** {n_cards} isolated circular cards (`02_cleaned_cards/`) segmented with an HSV white mask (low saturation, high value), which separates the white cards from the light wood table where a brightness threshold cannot. Each card's center and radius come from the peak of a distance transform, which still separates cards that touch.
- **Icon Detection:** Pixels clearly darker than a smoothed local estimate of the card background, or clearly colorful, are marked as icon; this handles uneven lighting across the card. An inner-disk mask removes the card-edge shadow, and dilation keeps multi-part icons (e.g. `?`, `!`) together.
- **Extracted Icon Crops:** {summary['total_labeled_icon_crops']} aspect-preserved, square-padded `224x224` RGB crops sorted across {summary['classes_present']}/{summary['total_target_classes']} Tier 1/2 classes (`03_icon_crops_by_class/`).

## Leakage-Free Split Summary (`04_splits/`)
Splits assign whole photo groups, so all crops from one photo stay in one split. With only {df['group_id'].nunique()} groups, a single random shuffle left validation with few classes, so the split is chosen by searching seeded random group assignments: train must contain every class, val and test must each hold 12–20% of the crops, and the assignment with the most classes in val and test is kept. Some physical cards were photographed more than once; since every Spot It card has a unique set of 8 symbols, photos whose cards share an identical symbol set are merged into one group (union-find), so the same physical card never appears in two splits. Merged groups: {merged_groups_text}.
- **Train (`train.csv`):** {summary['splits']['train']['crops']} crops ({summary['splits']['train']['photo_groups']} photo groups, {summary['splits']['train']['unique_classes']} classes)
- **Validation (`val.csv`):** {summary['splits']['val']['crops']} crops ({summary['splits']['val']['photo_groups']} photo groups, {summary['splits']['val']['unique_classes']} classes)
- **Test (`test.csv`):** {summary['splits']['test']['crops']} crops ({summary['splits']['test']['photo_groups']} photo groups, {summary['splits']['test']['unique_classes']} classes)

## Class Distribution & Augmentation Strategy
- **Class Frequency:** Min (present) = {summary['class_frequency']['min_present']}, Max = {summary['class_frequency']['max']}, Mean = {summary['class_frequency']['mean']}, Median = {summary['class_frequency']['median']}.
- **Zero-Count Classes ({len(missing_classes)}):** `{missing_classes}`
- **Low-Count Classes (1–2 crops, {len(low_count_classes)}):** `{low_count_classes}`
- **Augmentations (`spotit_dataset.py`):** Random $0^\\circ$–$360^\\circ$ rotation, $0.60\\times$–$1.15\\times$ scale jitter, affine translation/shear, and color jitter normalized with ImageNet statistics (`mean={IMAGENET_MEAN}`, `std={IMAGENET_STD}`).
"""
    with open(README_MD, "w", encoding="utf-8") as f:
        f.write(readme_text)

    print("Part 5 complete!")
    print(f"Saved 4 figures to {VIS_DIR}/")
    print(f"Saved stats to {STATS_JSON} and docs to {README_MD}")
    print(f"Classes present: {summary['classes_present']}/57 | Zero-count classes: {missing_classes}")


if __name__ == "__main__":
    build_visuals_and_docs()