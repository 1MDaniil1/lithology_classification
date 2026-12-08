"""Train on existing ImageFolder splits; choose best on val, evaluate test once."""
import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

from models import build_model, transfer_backbone
from plot_history import plot_history


class Letterbox:
    """Keep the entire RGB image, preserve aspect ratio, pad with black."""
    def __init__(self, width, height):
        self.size = (width, height)

    def __call__(self, image):
        image = ImageOps.contain(image, self.size, method=Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", self.size, (0, 0, 0))
        canvas.paste(image, ((self.size[0] - image.width) // 2, (self.size[1] - image.height) // 2))
        return canvas


def transform(args, training=False):
    steps = []
    if training:
        steps += [transforms.RandomHorizontalFlip(0.5),
                  transforms.ColorJitter(brightness=0.20, contrast=0.15,
                                         saturation=0.15, hue=0.005)]
        if args.illumination_augmentation:
            steps += [transforms.RandomAutocontrast(p=0.15)]
    steps += [Letterbox(args.width, args.height), transforms.ToTensor(),
              transforms.Normalize(getattr(args, "normalization_mean", (0.485, 0.456, 0.406)),
                                   getattr(args, "normalization_std", (0.229, 0.224, 0.225)))]
    return transforms.Compose(steps)


def fit_train_normalization(samples, width, height):
    """Pixel-weighted population statistics, clean train images including black padding."""
    total = np.zeros(3, dtype=np.float64)
    squared = np.zeros(3, dtype=np.float64)
    pixels = 0
    letterbox = Letterbox(width, height)
    for path, _ in tqdm(samples, desc="Train RGB mean/std"):
        with Image.open(path) as image:
            rgb = np.asarray(letterbox(image.convert("RGB")), dtype=np.float64) / 255.0
        total += rgb.sum(axis=(0, 1))
        squared += (rgb * rgb).sum(axis=(0, 1))
        pixels += rgb.shape[0] * rgb.shape[1]
    if not pixels:
        raise ValueError("Cannot normalize an empty train split")
    mean = total / pixels
    std = np.sqrt(np.maximum(squared / pixels - mean * mean, 0))
    if (std < 1e-8).any():
        raise ValueError("Train has a constant RGB channel")
    return mean.tolist(), std.tolist()


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def load_splits(args):
    loaders, classes, inventory, counts = {}, None, [], {}
    held_out = set()
    if args.val_fraction:
        if (args.data / "val").exists():
            raise ValueError("--val-fraction requires a dataset without val; existing splits are never replaced")
        source = datasets.ImageFolder(args.data / "train")
        rng = random.Random(args.seed)
        for label in range(len(source.classes)):
            paths = [path for path, y in source.samples if y == label]
            if len(paths) < 2:
                raise ValueError("Need at least two train images per class to create val")
            rng.shuffle(paths)
            count = max(1, min(len(paths) - 1, round(len(paths) * args.val_fraction)))
            held_out.update(paths[:count])
    for i, split in enumerate(("train", "val", "test")):
        source_split = "train" if held_out and split == "val" else split
        ds = datasets.ImageFolder(args.data / source_split, transform=transform(args, split == "train"))
        if held_out and split in ("train", "val"):
            ds.samples = [(p, y) for p, y in ds.samples if (p in held_out) == (split == "val")]
            ds.imgs = ds.samples
            ds.targets = [y for _, y in ds.samples]
        if classes is None:
            classes = ds.classes
        if ds.classes != classes:
            raise ValueError(f"Class folders differ in {split}: {ds.classes} != {classes}")
        counts[split] = dict(zip(classes, np.bincount(ds.targets, minlength=len(classes)).tolist()))
        for path, label in ds.samples:
            inventory.append((split, str(Path(path).relative_to(args.data)), classes[label]))
        loaders[split] = DataLoader(
            ds, batch_size=args.batch, shuffle=split == "train", num_workers=args.workers,
            pin_memory=args.device.startswith("cuda"), worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(args.seed + i),
        )
    policy = getattr(args, "normalization", "auto")
    policy = ("train" if args.init == "scratch" else "imagenet") if policy == "auto" else policy
    args.normalization = policy
    if policy == "train":
        args.normalization_mean, args.normalization_std = fit_train_normalization(
            loaders["train"].dataset.samples, args.width, args.height)
    else:
        args.normalization_mean = [0.485, 0.456, 0.406]
        args.normalization_std = [0.229, 0.224, 0.225]
    for split, loader in loaders.items():
        loader.dataset.transform = transform(args, split == "train")
    print(json.dumps({"normalization": policy, "mean": args.normalization_mean,
                      "std": args.normalization_std}), flush=True)
    return loaders, classes, inventory, counts


def metrics(target, predicted, classes):
    cm = confusion_matrix(target, predicted, labels=range(len(classes)))
    support = cm.sum(axis=1)
    present = support > 0
    if not present.any():
        raise ValueError("Evaluation requires samples")
    report = classification_report(target, predicted, labels=range(len(classes)),
                                   target_names=classes, output_dict=True, zero_division=0)
    # Keep all prediction columns: absent-class predictions remain errors.
    supported_report = classification_report(
        target, predicted, labels=np.flatnonzero(present),
        target_names=[c for c, keep in zip(classes, present) if keep],
        output_dict=True, zero_division=0)
    report["macro avg"] = supported_report["macro avg"]
    return {"accuracy": float(np.trace(cm) / cm.sum()),
            "macro_f1": report["macro avg"]["f1-score"],
            "evaluated_classes": [c for c, keep in zip(classes, present) if keep],
            "balanced_accuracy": float(np.mean(np.diag(cm)[present] / support[present])),
            "per_class": report}, cm


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    targets, probabilities = [], []
    total_loss = 0.0
    for x, y in tqdm(loader, desc="Evaluate", leave=False):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        targets.extend(y.cpu().tolist())
        probabilities.append(logits.softmax(1).cpu().numpy())
    return np.array(targets), np.concatenate(probabilities), total_loss / len(loader.dataset)


def save_evaluation(model, loader, device, classes, directory):
    directory.mkdir(exist_ok=False)
    target, probs, loss = predict(model, loader, device)
    pred = probs.argmax(1)
    result, cm = metrics(target, pred, classes)
    result["loss"] = loss
    (directory / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    normalized = np.divide(cm, cm.sum(axis=1, keepdims=True),
                           out=np.zeros_like(cm, dtype=float), where=cm.sum(axis=1, keepdims=True) > 0)
    for name, matrix in (("confusion_matrix", cm), ("confusion_matrix_normalized", normalized)):
        with (directory / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["true/predicted", *classes])
            writer.writerows([label, *row] for label, row in zip(classes, matrix))
        fig, ax = plt.subplots(figsize=(12, 10))
        plot = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1 if name.endswith("normalized") else None)
        ax.set(xticks=range(len(classes)), yticks=range(len(classes)), xticklabels=classes,
               yticklabels=classes, xlabel="Predicted", ylabel="True", title=name)
        plt.setp(ax.get_xticklabels(), rotation=90)
        for y in range(len(classes)):
            for x in range(len(classes)):
                value = f"{matrix[y, x]:.2f}" if name.endswith("normalized") else str(matrix[y, x])
                ax.text(x, y, value, ha="center", va="center", fontsize=7,
                        color="white" if matrix[y, x] > matrix.max() / 2 else "black")
        fig.colorbar(plot, ax=ax)
        fig.tight_layout()
        fig.savefig(directory / f"{name}.png", dpi=160)
        plt.close(fig)
    with (directory / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "true", "predicted", "confidence", *[f"p_{c}" for c in classes]])
        for (path, _), y, p in zip(loader.dataset.samples, target, probs):
            writer.writerow([path, classes[y], classes[p.argmax()], float(p.max()), *p.tolist()])
    return {k: result[k] for k in ("accuracy", "macro_f1", "balanced_accuracy", "loss")}


def _configure_freezing(model, args):
    if not args.freeze_backbone:
        return
    head_name = "fc" if args.model == "resnet18" else "classifier"
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(head_name + ".")
    if args.unfreeze_last_block:
        prefix = "layer4." if args.model == "resnet18" else "features.denseblock4."
        for name, parameter in model.named_parameters():
            if name.startswith(prefix):
                parameter.requires_grad = True


def _train_mode(model, args):
    model.train()
    if args.freeze_backbone:
        # Keep frozen BatchNorm statistics fixed; only the head/last block stays in train mode.
        for module in model.modules():
            parameters = list(module.parameters(recurse=False))
            if parameters and not any(parameter.requires_grad for parameter in parameters):
                module.eval()


def train(args, loaders, classes, counts):
    model = build_model(args.model, len(classes), args.init == "imagenet", args.dropout)
    if args.backbone_checkpoint:
        transfer = transfer_backbone(model, args.model, args.backbone_checkpoint)
        config_path = args.output / "config.json"
        config = json.loads(config_path.read_text())
        config["transfer"] = transfer
        config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
        print(f"Loaded backbone from {args.backbone_checkpoint}; new {len(classes)}-class head", flush=True)
    _configure_freezing(model, args)
    model = model.to(args.device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    class_weights = None
    if args.class_balanced:
        frequencies = np.asarray([counts["train"][name] for name in classes], dtype=np.float64)
        class_weights = torch.tensor(1.0 / np.sqrt(frequencies), dtype=torch.float32)
        class_weights = class_weights / class_weights.mean()
        class_weights = class_weights.to(args.device)
    scaler = torch.amp.GradScaler("cuda", enabled=args.device.startswith("cuda") and not args.no_amp)
    best_score, best_epoch = -1.0, 0
    with (args.output / "history.csv").open("w", newline="", buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=["epoch", "lr", "train_loss", "val_loss",
                                                    "accuracy", "macro_f1", "balanced_accuracy"])
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            if epoch <= args.warmup_epochs:
                factor = epoch / args.warmup_epochs
            else:
                progress = (epoch - args.warmup_epochs - 1) / max(1, args.epochs - args.warmup_epochs - 1)
                factor = 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2
            for group in optimizer.param_groups:
                group["lr"] = args.lr * factor
            _train_mode(model, args)
            running_loss = 0.0
            for x, y in tqdm(loaders["train"], desc=f"{args.model} {epoch}/{args.epochs}"):
                x, y = x.to(args.device), y.to(args.device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=torch.device(args.device).type, enabled=scaler.is_enabled()):
                    loss = nn.functional.cross_entropy(model(x), y, weight=class_weights)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                running_loss += loss.item() * len(y)
            target, probabilities, val_loss = predict(model, loaders["val"], args.device)
            scores, _ = metrics(target, probabilities.argmax(1), classes)
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                   "train_loss": running_loss / len(loaders["train"].dataset), "val_loss": val_loss,
                   **{k: scores[k] for k in ("accuracy", "macro_f1", "balanced_accuracy")}}
            writer.writerow(row)
            print(json.dumps(row), flush=True)
            checkpoint = {"state_dict": model.state_dict(), "classes": classes, "epoch": epoch,
                          "config": json.loads((args.output / "config.json").read_text()), "val": row}
            torch.save(checkpoint, args.output / "last.pt")
            if scores["macro_f1"] > best_score:
                best_score, best_epoch = scores["macro_f1"], epoch
                torch.save(checkpoint, args.output / "best.pt")
            if epoch - best_epoch >= args.patience:
                break
    plot_history(args.output)
    checkpoint = torch.load(args.output / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    summary = {"best_epoch": best_epoch, "selection_metric": "val_macro_f1"}
    for split in ("val", "test"):
        summary[split] = save_evaluation(model, loaders[split], args.device, classes, args.output / split)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("/home/nilyamb/lithology-training/prepared/masked17_independent_v1"))
    parser.add_argument("--model", choices=("resnet18", "densenet121"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing output is refused")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--init", choices=("imagenet", "scratch"), default="imagenet")
    initialization.add_argument("--backbone-checkpoint", type=Path,
                                help="Transfer our trained checkpoint; discard source classifier, train all layers")
    parser.add_argument("--val-fraction", type=float, default=0,
                        help="If no val exists, reserve this fraction per class from train in memory (e.g. 0.1)")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--width", type=int, default=498)
    parser.add_argument("--height", type=int, default=222)
    parser.add_argument("--lr", type=float, default=None, help="Default: 3e-5 ImageNet, 1e-3 scratch")
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--class-balanced", action="store_true",
                        help="Use sqrt-inverse-frequency class weights from the train split")
    parser.add_argument("--illumination-augmentation", action="store_true",
                        help="Add random autocontrast augmentation; no Gaussian blur")
    parser.add_argument("--freeze-backbone", action="store_true",
                        help="Freeze convolutional backbone and train only the classification head")
    parser.add_argument("--unfreeze-last-block", action="store_true",
                        help="With --freeze-backbone, also train the last convolutional block")
    parser.add_argument("--normalization", choices=("auto", "train", "imagenet"), default="auto",
                        help="auto: train RGB statistics for scratch, ImageNet statistics for pretrained")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    args.data, args.output = args.data.resolve(), args.output.resolve()
    if args.backbone_checkpoint:
        args.backbone_checkpoint = args.backbone_checkpoint.resolve()
        if not args.backbone_checkpoint.is_file():
            parser.error("Backbone checkpoint does not exist")
        args.init = "checkpoint"
    args.lr = args.lr if args.lr is not None else (1e-3 if args.init == "scratch" else 3e-5)
    if not math.isfinite(args.val_fraction) or not 0 <= args.val_fraction < 1:
        parser.error("Require 0 <= val-fraction < 1")
    if min(args.epochs, args.patience, args.batch) < 1 or min(args.width, args.height) < 32:
        parser.error("epochs/patience/batch must be positive, image dimensions >=32")
    if args.workers < 0 or not 0 <= args.warmup_epochs < args.epochs:
        parser.error("workers >=0; 0 <= warmup-epochs < epochs")
    if args.unfreeze_last_block and not args.freeze_backbone:
        parser.error("--unfreeze-last-block requires --freeze-backbone")
    if not math.isfinite(args.lr) or args.lr <= 0 or not 0 <= args.dropout < 1:
        parser.error("lr must be finite and positive; 0 <= dropout < 1")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("weight-decay must be finite and nonnegative")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA unavailable; use --device cpu or install CUDA PyTorch")
    if args.output == args.data or args.output.is_relative_to(args.data):
        parser.error("Output must be outside the dataset")
    if args.output.exists():
        parser.error("Output already exists; choose a new --output")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    loaders, classes, inventory, counts = load_splits(args)
    args.output.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(classes=classes, counts=counts, torch=str(torch.__version__), torchvision=str(torchvision.__version__),
                  preprocessing=f"RGB letterbox black padding; {args.normalization} mean/std; no crop",
                  augmentation=("train: horizontal flip, ColorJitter; optional autocontrast; no Gaussian blur"
                                if args.illumination_augmentation else
                                "train: horizontal flip, ColorJitter"),
                  selection_metric="val_macro_f1", optimizer="AdamW",
                  loss="sqrt_inverse_frequency" if args.class_balanced else "unweighted_cross_entropy")
    index = json.dumps(inventory, ensure_ascii=False)
    config["split_inventory_sha256"] = hashlib.sha256(index.encode()).hexdigest()
    (args.output / "split_inventory.json").write_text(index, encoding="utf-8")
    for name in ("preparation_config.json", "preparation_report.json"):
        if (args.data / name).is_file():
            shutil.copy2(args.data / name, args.output / name)
    for name in ("experiment.py", "models.py", "plot_history.py", "pyproject.toml", "uv.lock"):
        path = Path(__file__).parent / name
        if path.is_file():
            shutil.copy2(path, args.output / name)
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps({"classes": classes, "counts": counts}, indent=2), flush=True)
    train(args, loaders, classes, counts)


if __name__ == "__main__":
    main()
