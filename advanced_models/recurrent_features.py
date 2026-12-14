"""Shared cached image-to-sequence preprocessing for recurrent classifiers."""

import math

import torch.nn.functional as functional
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)


def image_to_sequence(images, sequence_length, feature_dim):
    """Pool normalized images into a compact row-major spatial sequence."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("Input must have shape [batch, 3, height, width].")
    pooled_width = math.ceil(feature_dim / 3)
    pooled = functional.adaptive_avg_pool2d(
        images, (sequence_length, pooled_width)
    )
    return pooled.permute(0, 2, 1, 3).reshape(
        images.shape[0], sequence_length, 3 * pooled_width
    )


class RecurrentImageDataset(Dataset):
    """Decode and cache pooled image sequences once per sample and worker."""

    def __init__(
        self,
        paths,
        labels,
        image_size,
        sequence_length,
        feature_dim,
    ):
        self.paths = paths
        self.labels = labels
        self.sequence_length = sequence_length
        self.feature_dim = feature_dim
        self.resize = transforms.Resize((image_size, image_size))
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(IMAGE_MEAN, IMAGE_STD)
        self.feature_cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        features = self.feature_cache.get(index)
        if features is None:
            with Image.open(self.paths[index]) as source:
                image = self.to_tensor(self.resize(source.convert("RGB")))
            image = self.normalize(image).unsqueeze(0)
            features = image_to_sequence(
                image, self.sequence_length, self.feature_dim
            ).squeeze(0)
            self.feature_cache[index] = features
        return features, self.labels[index]


def preprocess_recurrent_image(
    image,
    image_size,
    sequence_length,
    feature_dim,
):
    """Apply the training preprocessing to one inference image."""
    pipeline = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
    ])
    tensor = pipeline(image.convert("RGB")).unsqueeze(0)
    return image_to_sequence(tensor, sequence_length, feature_dim)
