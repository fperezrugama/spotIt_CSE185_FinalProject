import os
import json
import random
import pandas as pd

CROPS_DIR = "project4_data/03_icon_crops_by_class"
SPLITS_DIR = "project4_data/04_splits"

CLASSES = sorted([
    "lightbulb", "anchor", "apple", "cheese", "spiderweb", "spider", "tree",
    "babybottle", "snowman", "lips", "candle", "cactus", "lock", "carrot",
    "knight", "cat", "dog", "scissors", "key", "trebleclef", "clock", "clown",
    "ladybug", "heart", "pencil", "dolphin", "dinosaur", "hand", "dragon",
    "lightning", "bird", "exclamationpoint", "eye", "fire", "flower",
    "fourleafclover", "ghost", "greensplats", "hammer", "icecube", "igloo",
    "leaf", "moon", "skull", "snowflake", "sun", "sunglasses", "car",
    "tortoise", "stopsign", "water", "zebra", "questionmark", "compassrose",
    "basketball", "gingerbreadman", "cap"
])


def group_photos_by_physical_card(df: pd.DataFrame) -> pd.Series:
    """Returns a group_id per row so that photos showing the same physical card
    always land in the same split.

    Every Spot It card has a unique set of 8 symbols, so two cards with the same
    symbol set are the same physical card photographed again. Photos are linked
    whenever they share a card, and linked photos (including chains such as
    A-B, B-C) are merged into one group with union-find.
    """
    photos = sorted(df["source_photo"].str.replace(".jpg", "", regex=False).unique())
    parent = {p: p for p in photos}

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    card_symbols = df.groupby("card_id")["label"].apply(frozenset)
    first_photo_with = {}
    for card_id, symbols in card_symbols.items():
        photo = "_".join(card_id.split("_")[:2])
        if symbols in first_photo_with:
            parent[find(photo)] = find(first_photo_with[symbols])
        else:
            first_photo_with[symbols] = photo

    members = {}
    for p in photos:
        members.setdefault(find(p), []).append(p)
    group_name = {}
    for group in members.values():
        name = group[0] if len(group) == 1 else "GROUP_" + "_".join(p.split("_")[1] for p in sorted(group))
        for p in group:
            group_name[p] = name

    for name in sorted(set(group_name.values())):
        if name.startswith("GROUP_"):
            print(f"Merged photos sharing a physical card: {name}")

    photo_of_row = df["card_id"].str.split("_").str[:2].str.join("_")
    return photo_of_row.map(group_name)


def create_splits(seed: int = 42):
    os.makedirs(SPLITS_DIR, exist_ok=True)

    # Save exact index-to-class mapping for Member 2 (training) and Member 3 (inference)
    idx_to_class = {i: cls for i, cls in enumerate(CLASSES)}
    with open(os.path.join(SPLITS_DIR, "class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(idx_to_class, f, indent=2)

    records = []
    for label_idx, cls in enumerate(CLASSES):
        cls_folder = os.path.join(CROPS_DIR, cls)
        if not os.path.isdir(cls_folder):
            continue
        for fname in sorted(os.listdir(cls_folder)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue

            # Filename format: IMG_2174_c0_i2.png -> source photo is IMG_2174, card IMG_2174_c0
            parts = fname.split("_")
            photo_id = "_".join(parts[:2])
            card_id = "_".join(parts[:3])

            # Use POSIX forward slashes so CSV paths work on both WSL and Windows
            rel_path = f"{CROPS_DIR}/{cls}/{fname}"
            records.append({
                "filepath": rel_path,
                "label": cls,
                "label_idx": label_idx,
                "source_photo": f"{photo_id}.jpg",
                "card_id": card_id,
            })

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError(f"No labeled images found inside {CROPS_DIR}/")

    df["group_id"] = group_photos_by_physical_card(df)
    df = df.drop(columns=["card_id"])

    # Group-level shuffle (70% train, 15% val, 15% test)
    groups = sorted(df["group_id"].unique())
    rng = random.Random(seed)
    rng.shuffle(groups)

    n = len(groups)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    train_groups = set(groups[:n_train])
    val_groups = set(groups[n_train:n_train + n_val])

    def assign_split(g):
        if g in train_groups:
            return "train"
        if g in val_groups:
            return "val"
        return "test"

    df["split"] = df["group_id"].apply(assign_split)

    for split_name in ["train", "val", "test"]:
        sub = df[df["split"] == split_name].drop(columns=["split"])
        out_csv = os.path.join(SPLITS_DIR, f"{split_name}.csv")
        sub.to_csv(out_csv, index=False)
        print(
            f"{split_name.upper():5s} -> {len(sub):3d} crops | "
            f"{sub['group_id'].nunique():2d} photo groups | "
            f"{sub['label'].nunique():2d} unique classes"
        )


if __name__ == "__main__":
    create_splits()