"""Архитектуры torchvision; обучается вся сеть, заменяется только выходная голова."""
import hashlib
import torch
from torch import nn
from torchvision import models


def build_model(name, num_classes, pretrained=True, dropout=0.15):
    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.fc.in_features, num_classes))
    elif name == "densenet121":
        weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.densenet121(weights=weights)
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(model.classifier.in_features, num_classes))
    else:
        raise ValueError(f"Unknown model: {name}")
    return model


def transfer_backbone(model, name, path):
    """Load our checkpoint strictly, excluding only the old classification head."""
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, map_location="cpu", weights_only=True)
    if checkpoint["config"]["model"] != name:
        raise ValueError("Source checkpoint architecture differs from --model")
    prefix = "fc." if name == "resnet18" else "classifier."
    source = {k: v for k, v in checkpoint["state_dict"].items() if not k.startswith(prefix)}
    target = model.state_dict()
    expected = {k for k in target if not k.startswith(prefix)}
    if set(source) != expected:
        raise ValueError("Checkpoint backbone keys do not match; use a checkpoint from this project")
    if any(source[k].shape != target[k].shape for k in expected):
        raise ValueError("Checkpoint backbone tensor shapes do not match")
    target.update(source)
    model.load_state_dict(target, strict=True)
    return {"path": str(path), "sha256": digest, "epoch": checkpoint["epoch"],
            "classes": checkpoint["classes"], "source_config": checkpoint["config"],
            "head": "new random head; all backbone parameters trainable"}
