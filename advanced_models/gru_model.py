"""Standalone patch-embedding GRU classifier for tomato leaf images."""

import torch
from torch import nn

from advanced_models.recurrent_features import image_to_sequence


class PatchGRUClassifier(nn.Module):
    """Project pooled image rows to a compact sequence consumed by a GRU."""

    def __init__(
        self,
        number_of_classes,
        image_size=64,
        sequence_length=16,
        feature_dim=128,
        embedding_dim=None,
        hidden_size=64,
        num_layers=1,
        dropout=0.25,
    ):
        super().__init__()
        if image_size <= 0 or sequence_length <= 0 or feature_dim <= 0:
            raise ValueError("Image, sequence, and feature dimensions must be positive.")
        if number_of_classes <= 0:
            raise ValueError("At least one output class is required.")

        self.image_size = image_size
        self.sequence_length = sequence_length
        self.feature_dim = embedding_dim or feature_dim
        self.patch_count = sequence_length
        input_dim = 3 * ((feature_dim + 2) // 3)
        self.patch_embedding = nn.Linear(input_dim, self.feature_dim)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.patch_count, self.feature_dim)
        )
        self.input_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(
            input_size=self.feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, number_of_classes),
        )

    def patch_sequence(self, images):
        if images.ndim == 4:
            if tuple(images.shape[2:]) != (self.image_size, self.image_size):
                raise ValueError(
                    f"Input images must be {self.image_size} x {self.image_size} pixels."
                )
            images = image_to_sequence(
                images, self.sequence_length, self.feature_dim
            )
        if images.ndim != 3 or images.shape[1] != self.sequence_length:
            raise ValueError(
                f"Input sequence must have {self.sequence_length} time steps."
            )
        return self.patch_embedding(images) + self.position_embedding

    def forward(self, images):
        sequence = self.input_dropout(self.patch_sequence(images))
        _, hidden = self.gru(sequence)
        return self.classifier(hidden[-1])


def build_gru(number_of_classes, pretrained=False, **config):
    return PatchGRUClassifier(number_of_classes, **config)


def count_gru_parameters(number_of_classes, **config):
    model = build_gru(number_of_classes, **config)
    return sum(parameter.numel() for parameter in model.parameters())
