"""Torchvision ResNet18 for tomato leaf classification."""

from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_resnet18(number_of_classes, pretrained=True):
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, number_of_classes)
    return model


def build_resnet50(number_of_classes, pretrained=True):
    """Keep the original builder import compatible with the legacy route key."""
    return build_resnet18(number_of_classes, pretrained=pretrained)
