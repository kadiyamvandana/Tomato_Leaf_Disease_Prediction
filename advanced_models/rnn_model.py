"""Compact pooled-image sequence classifier using a vanilla RNN."""

import math

import torch
from torch import nn

from advanced_models.recurrent_features import image_to_sequence


class CNNRNNClassifier(nn.Module):
    """Pool image rows into a short sequence and classify it with a vanilla RNN."""

    def __init__(
        self,
        number_of_classes,
        image_size=64,
        sequence_length=16,
        feature_dim=128,
        hidden_size=64,
        num_layers=1,
        dropout=0.1,
    ):
        super().__init__()
        if number_of_classes <= 0:
            raise ValueError("At least one output class is required.")
        if image_size <= 0 or sequence_length <= 0 or feature_dim <= 0:
            raise ValueError("Image, sequence, and feature dimensions must be positive.")
        self.image_size = image_size
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.input_projection = nn.Linear(3 * math.ceil(feature_dim / 3), feature_dim)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, sequence_length, feature_dim)
        )
        self.input_dropout = nn.Dropout(dropout)
        self.rnn = nn.RNN(
            input_size=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            nonlinearity="tanh",
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, number_of_classes),
        )

    def feature_sequence(self, images):
        return image_to_sequence(images, self.sequence_length, self.feature_dim)

    def embed_sequence(self, sequence):
        if sequence.ndim == 4:
            sequence = self.feature_sequence(sequence)
        if sequence.ndim != 3 or sequence.shape[1] != self.sequence_length:
            raise ValueError(
                f"Input sequence must have {self.sequence_length} time steps."
            )
        return self.input_dropout(
            self.input_projection(sequence) + self.position_embedding
        )

    def forward(self, images):
        sequence = self.embed_sequence(images)
        outputs, _ = self.rnn(sequence)
        return self.classifier(outputs[:, -1, :])


def build_rnn(number_of_classes, pretrained=False, **config):
    return CNNRNNClassifier(
        number_of_classes,
        **config,
    )


def count_trainable_parameters(number_of_classes, **config):
    model = build_rnn(number_of_classes, **config)
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
