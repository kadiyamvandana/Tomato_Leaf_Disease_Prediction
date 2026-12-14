"""Torchvision ResNeXt50-32x4d for tomato leaf classification."""

from torch import nn
from torchvision.models import ResNeXt50_32X4D_Weights, resnext50_32x4d


def build_resnext50(number_of_classes, pretrained=True):
    weights = ResNeXt50_32X4D_Weights.DEFAULT if pretrained else None
    model = resnext50_32x4d(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, number_of_classes)
    return model
