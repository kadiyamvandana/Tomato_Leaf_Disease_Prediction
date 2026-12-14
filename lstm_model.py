
"""Standalone patch-embedding LSTM classifier for tomato leaf images."""

import torch
from torch import nn

from advanced_models.recurrent_features import image_to_sequence


class PatchLSTMClassifier(nn.Module):
    """Embed image patches as a spatial sequence and classify with an LSTM."""

    def __init__(
        self,
        number_of_classes,
        image_size=224,
        sequence_length=196,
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
        self.feature_dim = feature_dim

        embedding_dim = embedding_dim or feature_dim
        patch_features = 3 * ((feature_dim + 2) // 3)

        self.patch_embedding = nn.Linear(
            patch_features, embedding_dim
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(1, sequence_length, embedding_dim)
        )

        self.input_dropout = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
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
            if tuple(images.shape[2:]) != (
                self.image_size,
                self.image_size,
            ):
                raise ValueError(
                    f"Input images must be {self.image_size} x "
                    f"{self.image_size} pixels."
                )

            images = image_to_sequence(
                images,
                self.sequence_length,
                self.feature_dim,
            )

        if images.ndim != 3 or images.shape[1] != self.sequence_length:
            raise ValueError(
                f"Input sequence must have {self.sequence_length} time steps."
            )

        return (
            self.patch_embedding(images)
            + self.position_embedding
        )

    def forward(self, images):
        sequence = self.input_dropout(
            self.patch_sequence(images)
        )

        _, (hidden, _) = self.lstm(sequence)

        return self.classifier(hidden[-1])


def build_lstm_model(
    number_of_classes,
    image_size=224,
    sequence_length=196,
    feature_dim=128,
    patch_size=None,
    embedding_dim=None,
    hidden_size=128,
    num_layers=2,
    dropout=0.25,
):
    return PatchLSTMClassifier(
        number_of_classes=number_of_classes,
        image_size=image_size,
        sequence_length=sequence_length,
        feature_dim=feature_dim,
        embedding_dim=embedding_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )


def count_lstm_parameters(number_of_classes, **config):
    model = build_lstm_model(number_of_classes, **config)

    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )
