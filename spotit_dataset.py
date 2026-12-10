import json
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_spotit_transforms(img_size: int = 224):
    """
    Data augmentation tailored to Spot-It invariants:
    - 360-degree random rotation (icons appear at any angle on the card)
    - 0.60x to 1.15x scale jitter (simulates 2x-3x size variation across cards)
    - Brightness/contrast/saturation jitter (bridges Tier 1 ideal -> Tier 2 lighting)
    """
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomRotation(degrees=(0, 360), fill=(255, 255, 255)),
        transforms.RandomAffine(
            degrees=0,
            translate=(0.08, 0.08),
            scale=(0.60, 1.15),
            shear=8,
            fill=(255, 255, 255),
        ),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, eval_transform


class SpotItIconDataset(Dataset):
    def __init__(self, csv_path: str, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["filepath"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(int(row["label_idx"]), dtype=torch.long)
        return img, label


if __name__ == "__main__":
    # Sanity check: verify DataLoader outputs normalized (B, 3, 224, 224) tensors
    train_tf, eval_tf = get_spotit_transforms(224)
    train_ds = SpotItIconDataset("project4_data/04_splits/train.csv", transform=train_tf)
    val_ds = SpotItIconDataset("project4_data/04_splits/val.csv", transform=eval_tf)

    loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    images, labels = next(iter(loader))

    with open("project4_data/04_splits/class_mapping.json") as f:
        mapping = json.load(f)

    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")
    print(f"Batch tensor shape: {tuple(images.shape)} | dtype: {images.dtype}")
    print(f"Sample batch labels: {[mapping[str(i.item())] for i in labels[:5]]}")