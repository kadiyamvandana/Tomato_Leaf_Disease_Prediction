"""Torchvision ConvNeXt-Tiny for tomato leaf classification."""

from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny


def build_convnext_tiny(number_of_classes, pretrained=True):
    weights = ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
    model = convnext_tiny(weights=weights)
    model.classifier[2] = nn.Linear(
        model.classifier[2].in_features,
        number_of_classes,
    )
    return model
