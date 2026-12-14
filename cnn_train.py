"""Reusable PyTorch CNN architecture, training, and inference functions."""

import os
import random
import time

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from cnn_model import TomatoCNN
from dataset_service import PROJECT_ROOT, verified_image_paths

IMAGE_SIZE = 96
BATCH_SIZE = 32
LEARNING_RATE = 0.001
NUM_WORKERS = 2
EPOCHS = 3
MODEL_PATH = PROJECT_ROOT / "models" / "tomato_cnn.pth"
DEFAULT_TRAINING_CONFIG = {
    "epochs": EPOCHS,
    "batch_size": BATCH_SIZE,
    "image_size": IMAGE_SIZE,
    "learning_rate": LEARNING_RATE,
    "num_workers": NUM_WORKERS,
    "training_mode": "full",
    "quick_samples": 1000,
}


def validate_cnn_config(config):
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be an object.")
    result = {**DEFAULT_TRAINING_CONFIG, **config}
    epochs = result["epochs"]
    if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs != EPOCHS:
        raise ValueError(f"CNN training is fixed at {EPOCHS} epochs.")
    for key, minimum, maximum, label in (
        ("batch_size", 1, 64, "Batch size"),
        ("image_size", IMAGE_SIZE, IMAGE_SIZE, "Image size"),
        ("num_workers", 0, 8, "DataLoader workers"),
        ("quick_samples", 1, 5000, "Quick-test samples"),
    ):
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            if key == "image_size":
                raise ValueError(
                    "Image size must be 96 for the configured CNN training pipeline."
                )
            raise ValueError(f"{label} must be between {minimum} and {maximum}.")
    learning_rate = result["learning_rate"]
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not 0.000001 <= learning_rate <= 0.1
    ):
        raise ValueError("Learning rate must be between 0.000001 and 0.1.")
    if result["training_mode"] not in ("quick", "full"):
        raise ValueError("Training mode must be quick or full.")
    result["learning_rate"] = float(learning_rate)
    return result


class ImagePathDataset(Dataset):
    """Cache resized image tensors per worker to avoid repeated disk I/O."""

    def __init__(self, paths, labels, training=False, image_size=IMAGE_SIZE):
        self.paths = paths
        self.labels = labels
        self.training = training
        self.resize = transforms.Resize((image_size, image_size))
        self.to_tensor = transforms.PILToTensor()
        self.image_cache = {}

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = self.image_cache.get(index)
        if image is None:
            with Image.open(self.paths[index]) as source:
                image = self.to_tensor(self.resize(source.convert("RGB")))
            self.image_cache[index] = image
        if self.training and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=(2,))
        return image.float().div_(255.0), self.labels[index]


def _dataset_loaders(
    batch_size,
    progress_callback=None,
    include_training=True,
    num_workers=0,
    training_mode="full",
    quick_samples=1000,
    expected_class_names=None,
    image_size=IMAGE_SIZE,
):
    (
        class_names,
        train_paths,
        train_labels,
        val_paths,
        val_labels,
        invalid_images,
    ) = verified_image_paths(
        progress_callback,
        include_training,
        expected_class_names=expected_class_names,
    )
    if (include_training and not train_paths) or not val_paths:
        raise RuntimeError("Both training and validation images are required.")

    if include_training and training_mode == "quick":
        sample_count = min(quick_samples, len(train_paths))
        selected = sorted(random.Random(1337).sample(range(len(train_paths)), sample_count))
        train_paths = [train_paths[index] for index in selected]
        train_labels = [train_labels[index] for index in selected]

    loader_options = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_options.update({"persistent_workers": True, "prefetch_factor": 2})
    train_loader = None
    if include_training:
        train_loader = DataLoader(
            ImagePathDataset(
                train_paths, train_labels, training=True, image_size=image_size
            ),
            batch_size=batch_size,
            shuffle=True,
            **loader_options,
        )
    val_loader = DataLoader(
        ImagePathDataset(val_paths, val_labels, image_size=image_size),
        batch_size=batch_size,
        shuffle=False,
        **loader_options,
    )
    return class_names, train_loader, val_loader, invalid_images


def model_parameter_count(number_of_classes):
    return sum(parameter.numel() for parameter in TomatoCNN(number_of_classes).parameters())


def train_model(
    epochs,
    progress_callback,
    batch_size=BATCH_SIZE,
    learning_rate=LEARNING_RATE,
    num_workers=NUM_WORKERS,
    training_mode="full",
    quick_samples=1000,
    image_size=IMAGE_SIZE,
):
    """Train the CNN, preserving an earlier checkpoint until a run succeeds."""
    config = validate_cnn_config({
        "epochs": epochs,
        "batch_size": batch_size,
        "image_size": image_size,
        "learning_rate": learning_rate,
        "num_workers": num_workers,
        "training_mode": training_mode,
        "quick_samples": quick_samples,
    })
    torch.manual_seed(1337)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        device = torch.device("cpu")
    started_at = time.perf_counter()
    class_names, train_loader, val_loader, invalid_images = _dataset_loaders(
        config["batch_size"],
        progress_callback,
        num_workers=config["num_workers"],
        training_mode=config["training_mode"],
        quick_samples=config["quick_samples"],
        image_size=config["image_size"],
    )
    progress_callback({
        "stage": "initializing",
        "epoch": 0,
        "epochs": epochs,
        "device": device.type,
    })
    model = TomatoCNN(len(class_names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    loss_function = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }
    best_val_accuracy = -1.0
    train_samples = len(train_loader.dataset)
    val_samples = len(val_loader.dataset)
    total_samples = epochs * (train_samples + val_samples)
    samples_processed = 0
    sample_started_at = None
    staged_checkpoint = MODEL_PATH.with_name(
        f"{MODEL_PATH.stem}.training{MODEL_PATH.suffix}"
    )
    progress_callback({
        "stage": "training",
        "epoch": 0,
        "epochs": epochs,
        "history": {key: values[:] for key, values in history.items()},
        "best_val_accuracy": 0.0,
        "elapsed_seconds": time.perf_counter() - started_at,
        "device": device.type,
        "train_samples": train_samples,
        "val_samples": val_samples,
        "samples_processed": 0,
        "total_samples": total_samples,
        "training_mode": config["training_mode"],
    })

    try:
        for epoch in range(1, epochs + 1):
            epoch_started_at = time.perf_counter()
            model.train()
            train_loss_total = 0.0
            train_correct = 0
            train_seen = 0
            for batch_index, (images, labels) in enumerate(train_loader, start=1):
                if sample_started_at is None:
                    sample_started_at = time.perf_counter()
                images = images.to(device, non_blocking=use_amp)
                labels = labels.to(device, non_blocking=use_amp)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    logits = model(images)
                    loss = loss_function(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                train_loss_total += loss.item() * labels.size(0)
                train_correct += (logits.argmax(dim=1) == labels).sum().item()
                train_seen += labels.size(0)
                samples_processed += labels.size(0)
                progress_callback({
                    "stage": "training",
                    "epoch": epoch,
                    "epochs": epochs,
                    "batch": batch_index,
                    "batches": len(train_loader),
                    "train_loss": train_loss_total / train_seen,
                    "train_accuracy": train_correct / train_seen,
                    "history": {key: values[:] for key, values in history.items()},
                    "best_val_accuracy": best_val_accuracy,
                    "elapsed_seconds": time.perf_counter() - started_at,
                    "epoch_seconds": time.perf_counter() - epoch_started_at,
                    "device": device.type,
                    "train_samples": train_samples,
                    "val_samples": val_samples,
                    "samples_processed": samples_processed,
                    "total_samples": total_samples,
                    "sample_elapsed_seconds": time.perf_counter() - sample_started_at,
                    "training_mode": config["training_mode"],
                })

            model.eval()
            val_loss_total = 0.0
            val_correct = 0
            val_seen = 0
            expected_labels = []
            predicted_labels = []
            with torch.no_grad():
                for batch_index, (images, labels) in enumerate(val_loader, start=1):
                    images = images.to(device, non_blocking=use_amp)
                    labels = labels.to(device, non_blocking=use_amp)
                    with torch.autocast(device_type=device.type, enabled=use_amp):
                        logits = model(images)
                        loss = loss_function(logits, labels)
                    val_loss_total += loss.item() * labels.size(0)
                    val_correct += (logits.argmax(dim=1) == labels).sum().item()
                    val_seen += labels.size(0)
                    expected_labels.extend(labels.detach().cpu().tolist())
                    predicted_labels.extend(
                        logits.argmax(dim=1).detach().cpu().tolist()
                    )
                    samples_processed += labels.size(0)
                    progress_callback({
                        "stage": "validating",
                        "epoch": epoch,
                        "epochs": epochs,
                        "batch": batch_index,
                        "batches": len(val_loader),
                        "train_loss": train_loss_total / train_seen,
                        "train_accuracy": train_correct / train_seen,
                        "val_loss": val_loss_total / val_seen,
                        "val_accuracy": val_correct / val_seen,
                        "history": {key: values[:] for key, values in history.items()},
                        "best_val_accuracy": best_val_accuracy,
                        "elapsed_seconds": time.perf_counter() - started_at,
                        "epoch_seconds": time.perf_counter() - epoch_started_at,
                        "device": device.type,
                        "train_samples": train_samples,
                        "val_samples": val_samples,
                        "samples_processed": samples_processed,
                        "total_samples": total_samples,
                        "sample_elapsed_seconds": time.perf_counter() - sample_started_at,
                        "training_mode": config["training_mode"],
                    })

            metrics = {
                "epoch": epoch,
                "train_loss": train_loss_total / train_seen,
                "val_loss": val_loss_total / val_seen,
                "train_accuracy": train_correct / train_seen,
                "val_accuracy": val_correct / val_seen,
            }
            for key in history:
                history[key].append(metrics[key])
            if metrics["val_accuracy"] > best_val_accuracy:
                best_val_accuracy = metrics["val_accuracy"]
                from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

                report = classification_report(
                    expected_labels,
                    predicted_labels,
                    labels=list(range(len(class_names))),
                    target_names=class_names,
                    output_dict=True,
                    zero_division=0,
                )
                evaluation = {
                    "class_names": class_names,
                    "confusion_matrix": confusion_matrix(
                        expected_labels,
                        predicted_labels,
                        labels=list(range(len(class_names))),
                    ).tolist(),
                    "classification_report": report,
                    "accuracy": accuracy_score(expected_labels, predicted_labels),
                    "precision": report["macro avg"]["precision"],
                    "recall": report["macro avg"]["recall"],
                    "f1_score": report["macro avg"]["f1-score"],
                    "support": len(expected_labels),
                }
                MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                torch.save({
                    "state_dict": model.state_dict(),
                    "class_names": class_names,
                    "class_to_idx": {
                        name: index for index, name in enumerate(class_names)
                    },
                    "invalid_images": invalid_images,
                    "image_size": IMAGE_SIZE,
                    "history": {key: values[:] for key, values in history.items()},
                    "best_val_accuracy": best_val_accuracy,
                    "evaluation": evaluation,
                    "elapsed_seconds": time.perf_counter() - started_at,
                    "config": {
                        **config,
                        "optimizer": "Adam",
                        "loss": "CrossEntropyLoss",
                    },
                }, staged_checkpoint)
            progress_callback({
                **metrics,
                "stage": "training",
                "history": {key: values[:] for key, values in history.items()},
                "best_val_accuracy": best_val_accuracy,
                "elapsed_seconds": time.perf_counter() - started_at,
                "epoch_seconds": time.perf_counter() - epoch_started_at,
                "device": device.type,
                "train_samples": train_samples,
                "val_samples": val_samples,
                "samples_processed": samples_processed,
                "total_samples": total_samples,
                "sample_elapsed_seconds": time.perf_counter() - sample_started_at,
                "training_mode": config["training_mode"],
            })

        elapsed_seconds = time.perf_counter() - started_at
        checkpoint = torch.load(staged_checkpoint, map_location="cpu", weights_only=True)
        checkpoint.update({
            "history": {key: values[:] for key, values in history.items()},
            "best_val_accuracy": best_val_accuracy,
            "elapsed_seconds": elapsed_seconds,
            "invalid_images": invalid_images,
            "device": device.type,
            "train_samples": train_samples,
            "val_samples": val_samples,
            "samples_processed": samples_processed,
            "total_samples": total_samples,
            "sample_elapsed_seconds": time.perf_counter() - sample_started_at,
        })
        checkpoint["evaluation"]["training_time"] = elapsed_seconds
        checkpoint["evaluation"]["config"] = checkpoint["config"]
        temporary_path = staged_checkpoint.with_suffix(".tmp")
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(staged_checkpoint)
        progress_callback({
            "stage": "saving_checkpoint",
            "epoch": epochs,
            "epochs": epochs,
            "elapsed_seconds": elapsed_seconds,
            "device": device.type,
        })
        staged_checkpoint.replace(MODEL_PATH)
        return {
            **history,
            "best_val_accuracy": best_val_accuracy,
            "elapsed_seconds": elapsed_seconds,
            "class_names": class_names,
            "invalid_images": invalid_images,
            "model_path": str(MODEL_PATH),
            "config": checkpoint["config"],
            "device": device.type,
            "train_samples": train_samples,
            "val_samples": val_samples,
            "samples_processed": samples_processed,
            "total_samples": total_samples,
            "sample_elapsed_seconds": time.perf_counter() - sample_started_at,
            "evaluation": checkpoint["evaluation"],
        }
    finally:
        for temporary_path in (staged_checkpoint, staged_checkpoint.with_suffix(".tmp")):
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def load_model():
    if not MODEL_PATH.is_file():
        return None, None, None
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    class_names = checkpoint["class_names"]
    model = TomatoCNN(len(class_names))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, class_names, checkpoint


def predict_image(image):
    """Predict probabilities for an RGB PIL image using training preprocessing."""
    model, class_names, _ = load_model()
    if model is None:
        raise FileNotFoundError("No trained CNN model is available. Train the model first.")
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1).squeeze(0).tolist()
    best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {
        "predicted_class": class_names[best_index],
        "confidence": probabilities[best_index],
        "probabilities": [
            {"class_name": name, "probability": probability}
            for name, probability in zip(class_names, probabilities)
        ],
    }


def evaluate_model():
    """Return validation predictions and sklearn metrics from the saved model."""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

    model, class_names, checkpoint = load_model()
    if model is None:
        raise FileNotFoundError("No trained CNN model is available. Train the model first.")
    config = checkpoint.get("config", {})
    _, _, val_loader, _ = _dataset_loaders(
        config.get("batch_size", BATCH_SIZE),
        include_training=False,
        num_workers=config.get("num_workers", 0),
        expected_class_names=class_names,
        image_size=config.get("image_size", IMAGE_SIZE),
    )
    expected, predicted = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            logits = model(images)
            expected.extend(labels.tolist())
            predicted.extend(logits.argmax(dim=1).tolist())

    report = classification_report(
        expected,
        predicted,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(expected, predicted, labels=list(range(len(class_names))))
    return {
        "class_names": class_names,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "accuracy": accuracy_score(expected, predicted),
        "precision": report["macro avg"]["precision"],
        "recall": report["macro avg"]["recall"],
        "f1_score": report["macro avg"]["f1-score"],
        "training_time": checkpoint.get("elapsed_seconds"),
        "support": len(expected),
        "config": checkpoint["config"],
    }
