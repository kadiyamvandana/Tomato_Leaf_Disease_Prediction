"""Transfer-learning architectures supported by the dashboard."""

from advanced_models.convnext_model import build_convnext_tiny
from advanced_models.ann_model import build_ann
from advanced_models.efficientnet_model import build_efficientnet_b0
from advanced_models.gru_model import build_gru
from advanced_models.resnet_model import build_resnet18
from advanced_models.rnn_model import build_rnn
from advanced_models.resnext50_model import build_resnext50

MODEL_SPECS = {
    "ann": {
        "title": "Artificial Neural Network (ANN)",
        "description": (
            "A fully connected image classifier that pools RGB image pixels "
            "to a compact grid before dense classification layers."
        ),
        "architecture": (
            "224×224 RGB → 28×28 adaptive average pooling → flatten → "
            "dense ReLU layers → 10-class logits"
        ),
        "builder": build_ann,
        "route": "ann",
    },
    "resnet50": {
        "title": "ResNet18",
        "description": (
            "ImageNet-pretrained ResNet18 residual learning with a dataset-specific "
            "fully connected output layer."
        ),
        "architecture": (
            "7×7 stem → max pool → four basic residual stages "
            "(2/2/2/2 blocks) → global average pool → tomato-class logits"
        ),
        "builder": build_resnet18,
        "route": "resnet50",
    },
    "convnext_tiny": {
        "title": "ConvNeXt-Tiny",
        "description": (
            "ImageNet-pretrained convolutional stages with large-kernel "
            "depthwise blocks and a dataset-specific classifier."
        ),
        "architecture": (
            "4 ConvNeXt stages (96/192/384/768 channels) → global pooling "
            "and LayerNorm → tomato-class logits"
        ),
        "builder": build_convnext_tiny,
        "route": "convnext_tiny",
    },
    "efficientnet_b0": {
        "title": "EfficientNetB0",
        "description": (
            "ImageNet-pretrained compound-scaled convolutional blocks with a "
            "classifier sized for the local tomato disease classes."
        ),
        "architecture": (
            "MBConv stages with squeeze-and-excitation → global average pool "
            "→ tomato-class logits"
        ),
        "builder": build_efficientnet_b0,
        "route": "efficientnet_b0",
    },
    "resnext50": {
        "title": "ResNeXt50-32x4d",
        "description": (
            "ImageNet-pretrained grouped convolutions with cardinality 32 and "
            "a dataset-specific output layer."
        ),
        "architecture": (
            "ResNeXt50-32x4d grouped residual stages → global average pool "
            "→ tomato-class logits"
        ),
        "builder": build_resnext50,
        "route": "resnext50",
    },
    "rnn": {
        "title": "CNN + Vanilla RNN",
        "description": (
            "A compact CNN extracts spatial leaf features; each CNN feature-map "
            "location becomes one ordered input step for a vanilla PyTorch RNN."
        ),
        "architecture": (
            "224×224 RGB → CNN feature map [B, 256, 14, 14] → spatial sequence "
            "[B, 196, 256] → vanilla RNN → 10-class fully connected output"
        ),
        "builder": build_rnn,
        "route": "rnn",
    },
    "gru": {
        "title": "Patch-Embedding GRU",
        "description": (
            "A standalone GRU classifies a sequence of linearly embedded "
            "spatial image patches without a convolutional feature extractor."
        ),
        "architecture": (
            "224×224 RGB → 196 row-major 16×16 patches → 128-value linear "
            "embeddings + position → GRU → 10-class logits"
        ),
        "builder": build_gru,
        "route": "gru",
    },
}


def build_model(
    model_key,
    number_of_classes,
    pretrained=True,
    hidden_size=64,
    num_layers=1,
    image_size=64,
    sequence_length=16,
    feature_dim=128,
    dropout=0.25,
):
    """Construct one registered model with a classifier for the dataset."""
    try:
        builder = MODEL_SPECS[model_key]["builder"]
    except KeyError as error:
        raise ValueError(f"Unknown model: {model_key}") from error
    if model_key == "rnn":
        return builder(
            number_of_classes,
            pretrained=pretrained,
            image_size=image_size,
            sequence_length=sequence_length,
            feature_dim=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
    if model_key == "gru":
        return builder(
            number_of_classes,
            pretrained=pretrained,
            image_size=image_size,
            sequence_length=sequence_length,
            feature_dim=feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
    return builder(number_of_classes, pretrained=pretrained)
