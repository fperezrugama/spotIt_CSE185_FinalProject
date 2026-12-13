"""Train symbol classifiers from the development splits.

Run from the repository root with PYTHONPATH=src and
python -m spotit.models.train --help.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from spotit_dataset import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    SpotItIconDataset,
    get_spotit_transforms,
)

from ..classes import get_idx_to_class
from .cnn import CustomCNN
from .cnn_v2 import CustomCNNV2
from .resnet import SpotItResNet18


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "project4_data"
SPLITS = DATA / "04_splits"
CROPS = DATA / "03_icon_crops_by_class"
INPUT_SIZES = {"cnn": 64, "cnn_v2": 64, "resnet18": 224}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=INPUT_SIZES)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--fine-tune", action="store_true", help="Train ResNet18 layer4 after the frozen stage.")
    parser.add_argument("--extended-fine-tune", action="store_true",
                        help="Continue from the best layer4 checkpoint with layer3 and layer4.")
    parser.add_argument("--lr-scheduler", action="store_true",
                        help="Reduce learning rate when validation loss plateaus.")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Training loss only.")

    # Delay defaults so explicitly supplied options cannot be silently ignored.
    parser.add_argument("--input-size", type=int, choices=(64, 96, 128), help="CNN V2 only (default 64).")
    parser.add_argument("--dropout", type=float, help="CNN V2 only (default 0.3).")
    parser.add_argument("--fine-tune-learning-rate", type=float)
    parser.add_argument("--fine-tune-epochs", type=int)
    parser.add_argument("--extended-fine-tune-learning-rate", type=float)
    parser.add_argument("--extended-fine-tune-epochs", type=int)
    parser.add_argument("--scheduler-factor", type=float)
    parser.add_argument("--scheduler-patience", type=int)
    parser.add_argument("--min-learning-rate", type=float)
    args = parser.parse_args(argv)

    def scoped(name, default, enabled, requirement):
        if getattr(args, name) is None:
            setattr(args, name, default)
        elif not enabled:
            parser.error(f"--{name.replace('_', '-')} requires {requirement}.")

    if args.fine_tune and args.model != "resnet18":
        parser.error("--fine-tune requires --model resnet18.")
    if args.extended_fine_tune and not args.fine_tune:
        parser.error("--extended-fine-tune requires --fine-tune with resnet18.")
    scoped("input_size", INPUT_SIZES[args.model], args.model == "cnn_v2", "--model cnn_v2")
    scoped("dropout", 0.3, args.model == "cnn_v2", "--model cnn_v2")
    scoped("fine_tune_learning_rate", 1e-4, args.fine_tune, "--fine-tune")
    scoped("fine_tune_epochs", 20, args.fine_tune, "--fine-tune")
    scoped("extended_fine_tune_learning_rate", 1e-5, args.extended_fine_tune, "--extended-fine-tune")
    scoped("extended_fine_tune_epochs", 20, args.extended_fine_tune, "--extended-fine-tune")
    scoped("scheduler_factor", 0.5, args.lr_scheduler, "--lr-scheduler")
    scoped("scheduler_patience", 2, args.lr_scheduler, "--lr-scheduler")
    scoped("min_learning_rate", 1e-6, args.lr_scheduler, "--lr-scheduler")

    rates = [args.learning_rate]
    if args.fine_tune:
        rates.append(args.fine_tune_learning_rate)
    if args.extended_fine_tune:
        rates.append(args.extended_fine_tune_learning_rate)
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        parser.error("Stage learning rates must be finite and positive.")
    if args.lr_scheduler and not 0 <= args.min_learning_rate <= min(rates):
        parser.error("--min-learning-rate must be nonnegative and at most every active stage rate.")
    if not 0 < args.scheduler_factor < 1 or args.scheduler_patience < 0:
        parser.error("Scheduler factor must be in (0, 1) and scheduler patience must be nonnegative.")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and nonnegative.")
    if not 0 <= args.dropout <= 1 or not 0 <= args.label_smoothing <= 1:
        parser.error("Dropout and label smoothing must be in [0, 1].")
    for name in ("batch_size", "epochs", "patience", "fine_tune_epochs", "extended_fine_tune_epochs"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1.")
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295.")
    return args


def select_device(requested):
    """Choose CUDA, MPS, or CPU in that order for automatic selection."""
    available = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    if requested == "auto":
        requested = next(name for name, usable in available.items() if usable)
    if not available[requested]:
        raise ValueError(f"The requested device {requested!r} is unavailable.")
    return torch.device(requested)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def manifest_keys(dataset, manifest_name, class_mapping):
    """Validate the exact rows used by the dataset without decoding images."""
    columns = ("filepath", "source_photo", "group_id", "label_idx", "label")
    frame = dataset.df
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{manifest_name} is missing columns {sorted(missing)}.")
    if frame.empty:
        raise ValueError(f"{manifest_name} has no samples.")

    keys = {name: set() for name in columns[:3]}
    for row_number, row in enumerate(frame[list(columns)].itertuples(index=False), start=2):
        location = f"{manifest_name} row {row_number}"
        for name in columns[:3]:
            value = getattr(row, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{location} has an invalid {name}.")
        if class_mapping.get(str(row.label_idx)) != row.label:
            raise ValueError(f"{location} has an inconsistent label or label_idx.")

        # Member 1's CSV paths are relative to the repository root.
        path = Path(row.filepath).resolve()
        if not path.is_relative_to(CROPS) or not path.is_file():
            raise ValueError(f"{location} must reference an existing development crop under {CROPS}.")
        if path in keys["filepath"]:
            raise ValueError(f"{location} has a duplicate resolved filepath: {path}.")
        keys["filepath"].add(path)
        keys["source_photo"].add(row.source_photo.strip())
        keys["group_id"].add(row.group_id.strip())
    return keys


def development_datasets(input_size):
    """Load only the fixed development manifests and reject split leakage."""
    filenames = ("train.csv", "val.csv", "class_mapping.json")
    hashes = {name: hashlib.sha256((SPLITS / name).read_bytes()).hexdigest() for name in filenames}
    with (SPLITS / "class_mapping.json").open(encoding="utf-8") as file:
        class_mapping = json.load(file)
    expected = {str(index): name for index, name in get_idx_to_class(1).items()}
    if class_mapping != expected:
        raise ValueError("class_mapping.json disagrees with the Original Spot It class indices.")

    train_transform, val_transform = get_spotit_transforms(input_size)
    train = SpotItIconDataset(str(SPLITS / "train.csv"), transform=train_transform)
    val = SpotItIconDataset(str(SPLITS / "val.csv"), transform=val_transform)
    train_keys = manifest_keys(train, "train.csv", class_mapping)
    val_keys = manifest_keys(val, "val.csv", class_mapping)
    overlaps = {
        name: sorted(str(value) for value in train_keys[name] & val_keys[name])
        for name in train_keys
    }
    if any(overlaps.values()):
        details = "; ".join(
            f"{name} ({len(values)}): {values[:3]}"
            for name, values in overlaps.items() if values
        )
        raise ValueError(f"Training and validation overlap in {details}.")

    changed = [
        name for name in filenames
        if hashlib.sha256((SPLITS / name).read_bytes()).hexdigest() != hashes[name]
    ]
    if changed:
        raise ValueError(f"Dataset metadata changed during loading: {', '.join(changed)}.")

    coverage = {
        "train": sorted(set(train.df["label"])),
        "validation": sorted(set(val.df["label"])),
    }
    expected_labels = set(class_mapping.values())
    print(
        f"Class coverage | train {len(coverage['train'])}/{len(expected_labels)} | "
        f"validation {len(coverage['validation'])}/{len(expected_labels)}",
        flush=True,
    )
    missing_train = sorted(expected_labels.difference(coverage["train"]))
    if missing_train:
        raise ValueError(f"train.csv is missing expected classes: {', '.join(missing_train)}.")
    missing_val = sorted(expected_labels.difference(coverage["validation"]))
    if missing_val:
        print(f"Warning: val.csv is missing classes: {', '.join(missing_val)}.", flush=True)

    dataset_metadata = {
        "train_samples": len(train),
        "validation_samples": len(val),
        "class_coverage": coverage,
        "manifest_sha256": hashes,
    }
    return train, val, class_mapping, dataset_metadata


def run_epoch(model, loader, criterion, device, optimizer=None):
    """Accumulate mean cross-entropy and accuracy over individual samples."""
    loss_sum = correct = samples = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = criterion(logits, labels)
        batch_loss = loss.item()
        if not math.isfinite(batch_loss):
            raise ValueError("Encountered non-finite cross-entropy loss.")
        if optimizer is not None:
            loss.backward()
            optimizer.step()

        count = labels.size(0)
        loss_sum += batch_loss * count
        correct += logits.detach().argmax(dim=1).eq(labels).sum().item()
        samples += count

    return {"loss": loss_sum / samples, "accuracy": correct / samples, "samples": samples}


def train_epoch(model, loader, criterion, optimizer, device):
    """Enable training mode and update the trainable parameters."""
    model.train()
    return run_epoch(model, loader, criterion, device, optimizer)


@torch.inference_mode()
def validate_epoch(model, loader, criterion, device):
    """Evaluate deterministically with gradients and BatchNorm updates disabled."""
    model.eval()
    return run_epoch(model, loader, criterion, device)


def fit_stage(model, train_loader, val_loader, device, run_dir, configuration):
    """Fit one stage with a fresh Adam optimizer and select by validation loss."""
    stage = configuration["stage"]
    settings = configuration["training"]
    configuration = {
        **configuration,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    optimizer = torch.optim.Adam(
        (param for param in model.parameters() if param.requires_grad),
        lr=settings["learning_rate"],
        weight_decay=settings.get("weight_decay", 0.0),
    )
    scheduler = None
    if settings.get("lr_scheduler"):
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=settings["scheduler_factor"],
            patience=settings["scheduler_patience"], min_lr=settings["min_learning_rate"],
            threshold=0.0, eps=0.0,
        )
    train_loss = nn.CrossEntropyLoss(label_smoothing=settings.get("label_smoothing", 0.0))
    validation_loss = nn.CrossEntropyLoss()
    checkpoint_path = run_dir / f"{stage}.best.pt"
    history_path = run_dir / f"{stage}.history.json"
    history = {**configuration, "epochs": [], "best_epoch": None}
    best_loss = math.inf
    stale_epochs = 0

    for epoch in range(1, settings["epochs"] + 1):
        rate = optimizer.param_groups[0]["lr"]
        train = train_epoch(model, train_loader, train_loss, optimizer, device)
        val = validate_epoch(model, val_loader, validation_loss, device)
        if scheduler is not None:
            scheduler.step(val["loss"])
        next_rate = optimizer.param_groups[0]["lr"]
        history["epochs"].append({
            "epoch": epoch, "train": train, "validation": val,
            "learning_rate": rate, "next_learning_rate": next_rate,
        })

        if val["loss"] < best_loss:
            best_loss = val["loss"]
            stale_epochs = 0
            history["best_epoch"] = epoch
            history["best_validation"] = val
            checkpoint = {
                **configuration,
                "best_epoch": epoch,
                "validation": val,
                "learning_rate": rate,
                "next_learning_rate": next_rate,
                "model_state_dict": {
                    name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
                },
            }
            temporary_path = checkpoint_path.with_suffix(".tmp")
            torch.save(checkpoint, temporary_path)
            temporary_path.replace(checkpoint_path)
        else:
            stale_epochs += 1

        temporary_path = history_path.with_suffix(".tmp")
        temporary_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        temporary_path.replace(history_path)
        print(
            f"{stage} epoch {epoch}/{settings['epochs']} | "
            f"train loss {train['loss']:.4f}, accuracy {train['accuracy']:.2%} | "
            f"lr {rate:g}, next lr {next_rate:g} | "
            f"val loss {val['loss']:.4f}, accuracy {val['accuracy']:.2%}",
            flush=True,
        )
        if stale_epochs >= settings["patience"]:
            print(f"Early stopping at epoch {epoch}.")
            break
    best = history["best_validation"]
    print(
        f"{stage} complete | epochs {len(history['epochs'])} | best epoch {history['best_epoch']} | "
        f"best val loss {best['loss']:.4f} | val accuracy at best epoch {best['accuracy']:.2%}\n"
        f"Checkpoint: {checkpoint_path}\n"
        f"Training history: {history_path}",
        flush=True,
    )
    return checkpoint_path


def train(args):
    if Path.cwd().resolve() != ROOT:
        raise ValueError("Run the training command from the repository root.")
    device = select_device(args.device)
    seed_everything(args.seed)
    input_size = args.input_size
    train_data, val_data, class_mapping, dataset_metadata = development_datasets(input_size)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False)

    num_classes = len(class_mapping)
    pretrained = args.model == "resnet18"
    if pretrained:
        model = SpotItResNet18(num_classes=num_classes, pretrained=True, freeze_backbone=True)
        stage = "resnet18-frozen"
    elif args.model == "cnn_v2":
        model = CustomCNNV2(num_classes=num_classes, dropout=args.dropout)
        stage = "cnn_v2"
    else:
        model = CustomCNN(num_classes=num_classes)
        stage = "cnn"
    model.to(device)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{args.model}-", dir=results))
    print(f"Training samples {len(train_data)} | validation samples {len(val_data)} | device {device}")
    print(f"Run directory {run_dir}", flush=True)

    settings = {
        "optimizer": "Adam",
        "loss": "cross_entropy",
        "validation_loss": "cross_entropy",
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "lr_scheduler": args.lr_scheduler,
        "scheduler_factor": args.scheduler_factor,
        "scheduler_patience": args.scheduler_patience,
        "min_learning_rate": args.min_learning_rate,
        "selection_metric": "validation_loss",
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "patience": args.patience,
        "seed": args.seed,
        "device": str(device),
    }
    configuration = {
        "architecture": type(model).__name__,
        "dropout": None if pretrained else model.dropout.p,
        "num_classes": num_classes,
        "class_mapping": class_mapping,
        "input_shape": [3, input_size, input_size],
        "color_mode": "RGB",
        "normalization": {"mean": IMAGENET_MEAN, "std": IMAGENET_STD},
        "dataset": dataset_metadata,
        "versions": {"torch": str(torch.__version__), "torchvision": str(torchvision.__version__)},
        "stage": stage,
        "initialization": "ImageNet" if pretrained else "random",
        "training": settings,
    }
    best = fit_stage(model, train_loader, val_loader, device, run_dir, configuration)
    stages = []
    if args.fine_tune:
        stages.append(("resnet18-layer4", model.unfreeze_last_block,
                       args.fine_tune_learning_rate, args.fine_tune_epochs))
    if args.extended_fine_tune:
        stages.append(("resnet18-layer3-layer4", model.unfreeze_last_two_blocks,
                       args.extended_fine_tune_learning_rate, args.extended_fine_tune_epochs))

    for stage, unfreeze, rate, epochs in stages:
        checkpoint = torch.load(best, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        unfreeze()
        configuration = {
            **configuration,
            "stage": stage,
            "initialization": best.name,
            "training": {**settings, "learning_rate": rate, "epochs": epochs},
        }
        best = fit_stage(model, train_loader, val_loader, device, run_dir, configuration)


def main():
    args = parse_args()
    try:
        train(args)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Training stopped: {error}") from error


if __name__ == "__main__":
    main()
