"""CNN feature extractors without pretrained weights or classification heads."""
from torch import nn
from torchvision import models

DIMENSIONS = {'resnet18': 512, 'resnet50': 2048, 'efficientnet_b0': 1280}


def feature_backbone(name):
    if name not in DIMENSIONS:
        raise ValueError(f'Unsupported backbone: {name}')
    model = getattr(models, name)(weights=None)
    if name.startswith('resnet'):
        model.fc = nn.Identity()
    else:
        model.classifier = nn.Identity()
    return model
