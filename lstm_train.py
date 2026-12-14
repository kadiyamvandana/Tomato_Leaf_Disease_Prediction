"""Independent training, evaluation, checkpoint, and prediction pipeline for LSTM."""

import json
import os
import random
import time
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset

from advanced_models.recurrent_features import (
    RecurrentImageDataset,
    preprocess_recurrent_image,
)
from dataset_service import PROJECT_ROOT, verified_image_paths
from lstm_model import build_lstm_model

LSTM_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "lstm_model.pth"
LSTM_DEFAULT_CONFIG = {
    "epochs": 5,
    "batch_size": 8,
    "learning_rate": 0.001,
    "image_size": 64,
    "sequence_length": 16,
    "feature_dim": 128,
    "hidden_size": 64,
    "num_layers": 1,
    "dropout": 0.25,
    "training_mode": "full",
    "quick_samples": 1000,
    "num_workers": 2,
    "cpu_threads": min(4, os.cpu_count() or 1),
    "early_stopping_patience": 3,
    "lr_scheduler_patience": 1,
}


def validate_lstm_config(config):
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be an object.")
    result = {**LSTM_DEFAULT_CONFIG, **config}
    integer_ranges = {
        "epochs": (1, 50, "Epochs"),
        "batch_size": (1, 64, "Batch size"),
        "hidden_size": (16, 512, "Hidden size"),
        "num_layers": (1, 4, "LSTM layers"),
        "image_size": (32, 512, "Image size"),
        "sequence_length": (1, 256, "Sequence length"),
        "feature_dim": (16, 512, "Feature dimension"),
        "quick_samples": (1, 5000, "Quick-test samples"),
        "num_workers": (0, 8, "DataLoader workers"),
        "cpu_threads": (1, os.cpu_count() or 1, "CPU threads"),
        "early_stopping_patience": (1, 20, "Early-stopping patience"),
        "lr_scheduler_patience": (1, 20, "Scheduler patience"),
    }
    for key, (minimum, maximum, label) in integer_ranges.items():
        value = result[key]
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            raise ValueError(f"{label} must be between {minimum} and {maximum}.")
    learning_rate = result["learning_rate"]
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not 0.000001 <= learning_rate <= 0.1
    ):
        raise ValueError("Learning rate must be between 0.000001 and 0.1.")
    dropout = result["dropout"]
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or not 0 <= dropout <= 0.8:
        raise ValueError("Dropout must be between 0 and 0.8.")
    if result["training_mode"] not in ("quick", "full"):
        raise ValueError("Training mode must be quick or full.")
    result["learning_rate"] = float(learning_rate)
    result["dropout"] = float(dropout)
    result["optimizer"] = "Adam"
    result["loss"] = "CrossEntropyLoss"
    return result


class LSTMImageDataset(RecurrentImageDataset):
    """Load cached image sequences with the configured recurrent representation."""

    def __init__(self, paths, labels, config, training=False):
        super().__init__(
            paths,
            labels,
            config["image_size"],
            config["sequence_length"],
            config["feature_dim"],
        )


def _balanced_subset(paths, labels, sample_limit, class_count):
    if sample_limit >= len(paths):
        return paths, labels
    grouped = [[] for _ in range(class_count)]
    for index, label in enumerate(labels):
        grouped[label].append(index)
    randomizer = random.Random(1337)
    for group in grouped:
        randomizer.shuffle(group)
    selected = []
    while len(selected) < sample_limit:
        advanced = False
        for group in grouped:
            if group and len(selected) < sample_limit:
                selected.append(group.pop())
                advanced = True
        if not advanced:
            break
    selected.sort()
    return [paths[index] for index in selected], [labels[index] for index in selected]


def _dataset_loaders(
    config,
    progress_callback=None,
    include_training=True,
    expected_class_names=None,
):
    (
        class_names,
        train_paths,
        train_labels,
        val_paths,
        val_labels,
        invalid_images,
    ) = verified_image_paths(
        progress_callback=progress_callback,
        include_training=include_training,
        expected_class_names=expected_class_names,
    )
    if len(class_names) != 10:
        raise RuntimeError(
            f"The LSTM classifier requires 10 disease classes; found {len(class_names)}."
        )
    if include_training and not train_paths:
        raise RuntimeError("The training split has no readable images.")
    if not val_paths:
        raise RuntimeError("The validation split has no readable images.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = config["num_workers"]
    loader_options = {
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = 2
    train_loader = None
    if include_training:
        if config["training_mode"] == "quick":
            train_paths, train_labels = _balanced_subset(
                train_paths,
                train_labels,
                config["quick_samples"],
                len(class_names),
            )
        train_loader = DataLoader(
            LSTMImageDataset(train_paths, train_labels, config, training=True),
            batch_size=config["batch_size"],
            shuffle=True,
            **loader_options,
        )
    val_loader = DataLoader(
        LSTMImageDataset(val_paths, val_labels, config),
        batch_size=config["batch_size"],
        shuffle=False,
        **loader_options,
    )
    return class_names, train_loader, val_loader, invalid_images


def _calculate_metrics(expected, predicted, class_names, val_loss):
    labels = list(range(len(class_names)))
    report = classification_report(
        expected,
        predicted,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(expected, predicted, labels=labels)
    return {
        "accuracy": float(accuracy_score(expected, predicted)),
        "precision": float(report["macro avg"]["precision"]),
        "recall": float(report["macro avg"]["recall"]),
        "f1_score": float(report["macro avg"]["f1-score"]),
        "val_loss": float(val_loss),
        "support": len(expected),
        "class_names": class_names,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }


def _save_checkpoint(path, checkpoint):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temporary_path)
    temporary_path.replace(path)
    metadata = {key: value for key, value in checkpoint.items() if key != "state_dict"}
    metadata_path = path.with_suffix(".json")
    temporary_metadata_path = metadata_path.with_suffix(".tmp")
    with temporary_metadata_path.open("w", encoding="utf-8") as output:
        json.dump(metadata, output)
    temporary_metadata_path.replace(metadata_path)


def train_lstm_model(config=None, progress_callback=None):
    """Train the standalone patch-embedding LSTM and atomically save its best model."""
    config = validate_lstm_config(config)
    started_at = time.perf_counter()
    if progress_callback:
        progress_callback({"stage": "checking_dataset", "checked": 0, "total": 0})
    class_names, train_loader, val_loader, invalid_images = _dataset_loaders(
        config,
        progress_callback=progress_callback,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(config["cpu_threads"])
    if progress_callback:
        progress_callback({
            "stage": "initializing",
            "device": device.type,
            "training_mode": config["training_mode"],
        })

    model = build_lstm_model(
        len(class_names),
        image_size=config["image_size"],
        sequence_length=config["sequence_length"],
        feature_dim=config["feature_dim"],
        embedding_dim=config["feature_dim"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=config["lr_scheduler_patience"],
    )
    loss_function = nn.CrossEntropyLoss()
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    stopped_early = False
    epochs_completed = 0
    best_evaluation = None
    training_path = LSTM_CHECKPOINT_PATH.with_name(
        f"{LSTM_CHECKPOINT_PATH.stem}.training{LSTM_CHECKPOINT_PATH.suffix}"
    )
    total_samples = config["epochs"] * (
        len(train_loader.dataset) + len(val_loader.dataset)
    )
    samples_processed = 0
    sample_started_at = None
    if progress_callback:
        progress_callback({
            "stage": "training",
            "epoch": 0,
            "epochs": config["epochs"],
            "batch": 0,
            "batches": len(train_loader),
            "train_batches": len(train_loader),
            "val_batches": len(val_loader),
            "train_samples": len(train_loader.dataset),
            "val_samples": len(val_loader.dataset),
            "samples_processed": 0,
            "total_samples": total_samples,
            "history": history,
            "device": device.type,
            "training_mode": config["training_mode"],
            "elapsed_seconds": time.perf_counter() - started_at,
        })

    try:
        for epoch in range(1, config["epochs"] + 1):
            epochs_completed = epoch
            epoch_started_at = time.perf_counter()
            model.train()
            train_loss_total = 0.0
            train_correct = 0
            train_seen = 0
            train_batches = len(train_loader)
            val_batches = len(val_loader)
            for batch_index, (images, labels) in enumerate(train_loader, start=1):
                if sample_started_at is None:
                    sample_started_at = time.perf_counter()
                images = images.to(device)
                labels = labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = loss_function(logits, labels)
                loss.backward()
                optimizer.step()
                train_loss_total += loss.item() * labels.size(0)
                train_correct += (logits.argmax(dim=1) == labels).sum().item()
                train_seen += labels.size(0)
                samples_processed += labels.size(0)
                if progress_callback:
                    progress_callback({
                        "stage": "training",
                        "epoch": epoch,
                        "epochs": config["epochs"],
                        "batch": batch_index,
                        "batches": train_batches,
                        "train_batches": train_batches,
                        "val_batches": val_batches,
                        "train_loss": train_loss_total / train_seen,
                        "train_accuracy": train_correct / train_seen,
                        "train_samples": len(train_loader.dataset),
                        "val_samples": len(val_loader.dataset),
                        "samples_processed": samples_processed,
                        "total_samples": total_samples,
                        "device": device.type,
                        "training_mode": config["training_mode"],
                        "elapsed_seconds": time.perf_counter() - started_at,
                        "sample_elapsed_seconds": time.perf_counter() - sample_started_at,
                        "epoch_seconds": time.perf_counter() - epoch_started_at,
                    })

            model.eval()
            val_loss_total = 0.0
            val_correct = 0
            val_seen = 0
            expected, predicted = [], []
            with torch.inference_mode():
                for batch_index, (images, labels) in enumerate(val_loader, start=1):
                    images = images.to(device)
                    labels = labels.to(device)
                    logits = model(images)
                    loss = loss_function(logits, labels)
                    predictions = logits.argmax(dim=1)
                    val_loss_total += loss.item() * labels.size(0)
                    val_correct += (predictions == labels).sum().item()
                    val_seen += labels.size(0)
                    expected.extend(labels.cpu().tolist())
                    predicted.extend(predictions.cpu().tolist())
                    samples_processed += labels.size(0)
                    if progress_callback:
                        progress_callback({
                            "stage": "validating",
                            "epoch": epoch,
                            "epochs": config["epochs"],
                            "batch": batch_index,
                            "batches": val_batches,
                            "train_batches": train_batches,
                            "val_batches": val_batches,
                            "train_loss": train_loss_total / train_seen,
                            "train_accuracy": train_correct / train_seen,
                            "val_loss": val_loss_total / val_seen,
                            "val_accuracy": val_correct / val_seen,
                            "train_samples": len(train_loader.dataset),
                            "val_samples": len(val_loader.dataset),
                            "samples_processed": samples_processed,
                            "total_samples": total_samples,
                            "device": device.type,
                            "training_mode": config["training_mode"],
                            "elapsed_seconds": time.perf_counter() - started_at,
                            "sample_elapsed_seconds": time.perf_counter() - sample_started_at,
                            "epoch_seconds": time.perf_counter() - epoch_started_at,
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
            scheduler.step(metrics["val_loss"])
            if metrics["val_loss"] < best_val_loss:
                best_val_loss = metrics["val_loss"]
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            if metrics["val_accuracy"] > best_val_accuracy:
                best_val_accuracy = metrics["val_accuracy"]
                best_evaluation = _calculate_metrics(
                    expected, predicted, class_names, metrics["val_loss"]
                )
                _save_checkpoint(training_path, {
                    "format_version": 1,
                    "model_key": "lstm",
                    "architecture": "patch_embedding_lstm",
                    "state_dict": {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    },
                    "class_names": class_names,
                    "class_to_idx": {
                        name: index for index, name in enumerate(class_names)
                    },
                    "history": {key: values[:] for key, values in history.items()},
                    "best_val_accuracy": best_val_accuracy,
                    "elapsed_seconds": time.perf_counter() - started_at,
                    "invalid_images": invalid_images,
                    "config": config,
                    "evaluation": best_evaluation,
                    "epochs_completed": epochs_completed,
                })
            if progress_callback:
                progress_callback({
                    **metrics,
                    "stage": "training",
                    "batch": train_batches,
                    "batches": train_batches,
                    "train_batches": train_batches,
                    "val_batches": val_batches,
                    "history": {key: values[:] for key, values in history.items()},
                    "best_val_accuracy": best_val_accuracy,
                    "elapsed_seconds": time.perf_counter() - started_at,
                    "sample_elapsed_seconds": time.perf_counter() - sample_started_at,
                    "epoch_seconds": time.perf_counter() - epoch_started_at,
                    "samples_processed": samples_processed,
                    "total_samples": total_samples,
                    "estimated_remaining_seconds": (
                        (time.perf_counter() - sample_started_at)
                        / samples_processed
                        * max(0, total_samples - samples_processed)
                        if sample_started_at is not None and samples_processed else 0.0
                    ),
                    "device": device.type,
                    "training_mode": config["training_mode"],
                    "epochs_completed": epochs_completed,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                })
            if epochs_without_improvement >= config["early_stopping_patience"]:
                stopped_early = True
                break

        elapsed_seconds = time.perf_counter() - started_at
        checkpoint = load_lstm_checkpoint(training_path)
        checkpoint.update({
            "history": {key: values[:] for key, values in history.items()},
            "best_val_accuracy": best_val_accuracy,
            "elapsed_seconds": elapsed_seconds,
            "evaluation": best_evaluation,
            "config": config,
            "device": device.type,
            "train_samples": len(train_loader.dataset),
            "val_samples": len(val_loader.dataset),
            "samples_processed": samples_processed,
            "total_samples": total_samples,
            "epochs_completed": epochs_completed,
            "stopped_early": stopped_early,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "sample_elapsed_seconds": (
                time.perf_counter() - sample_started_at
                if sample_started_at is not None else 0.0
            ),
        })
        _save_checkpoint(training_path, checkpoint)
        if progress_callback:
            progress_callback({
                "stage": "saving_checkpoint",
                "epoch": config["epochs"],
                "epochs_completed": epochs_completed,
                "stopped_early": stopped_early,
                "epochs": config["epochs"],
                "elapsed_seconds": elapsed_seconds,
                "device": device.type,
                "training_mode": config["training_mode"],
            })
        training_path.replace(LSTM_CHECKPOINT_PATH)
        training_path.with_suffix(".json").replace(
            LSTM_CHECKPOINT_PATH.with_suffix(".json")
        )
        return {
            "history": history,
            "best_val_accuracy": best_val_accuracy,
            "elapsed_seconds": elapsed_seconds,
            "invalid_images": invalid_images,
            "config": config,
            "evaluation": best_evaluation,
            "model_path": str(LSTM_CHECKPOINT_PATH),
            "device": device.type,
            "train_samples": len(train_loader.dataset),
            "val_samples": len(val_loader.dataset),
            "samples_processed": samples_processed,
            "total_samples": total_samples,
            "epochs_completed": epochs_completed,
            "stopped_early": stopped_early,
            "sample_elapsed_seconds": (
                time.perf_counter() - sample_started_at
                if sample_started_at is not None else 0.0
            ),
        }
    finally:
        for temporary_path in (training_path, training_path.with_suffix(".json")):
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def load_lstm_checkpoint(path=None):
    path = path or LSTM_CHECKPOINT_PATH
    if not path.is_file():
        raise FileNotFoundError("No trained LSTM checkpoint is available.")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError) as error:
        raise RuntimeError(f"Unable to read the LSTM checkpoint: {error}") from error
    if not isinstance(checkpoint, dict) or checkpoint.get("model_key") != "lstm":
        raise RuntimeError("The checkpoint is not an LSTM model checkpoint.")
    class_names = checkpoint.get("class_names")
    mapping = checkpoint.get("class_to_idx")
    if (
        not isinstance(class_names, list)
        or len(class_names) != 10
        or mapping != {name: index for index, name in enumerate(class_names)}
    ):
        raise RuntimeError("The LSTM checkpoint has an invalid class mapping.")
    required = ("state_dict", "config", "history", "evaluation")
    if any(key not in checkpoint for key in required):
        raise RuntimeError("The LSTM checkpoint is missing required model data.")
    return checkpoint


def read_lstm_checkpoint_metadata():
    metadata_path = LSTM_CHECKPOINT_PATH.with_suffix(".json")
    if not metadata_path.is_file():
        return load_lstm_checkpoint()
    try:
        with metadata_path.open(encoding="utf-8") as source:
            checkpoint = json.load(source)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Unable to read LSTM checkpoint metadata: {error}") from error
    if checkpoint.get("model_key") != "lstm":
        raise RuntimeError("The saved metadata does not belong to the LSTM model.")
    if checkpoint.get("class_to_idx") != {
        name: index for index, name in enumerate(checkpoint.get("class_names", []))
    }:
        raise RuntimeError("The LSTM checkpoint metadata has an invalid class mapping.")
    return checkpoint


def load_lstm_model():
    checkpoint = load_lstm_checkpoint()
    config = checkpoint["config"]
    model = build_lstm_model(
        len(checkpoint["class_names"]),
        image_size=config["image_size"],
        sequence_length=config["sequence_length"],
        feature_dim=config["feature_dim"],
        embedding_dim=config["feature_dim"],
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
    )
    try:
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    except (RuntimeError, ValueError) as error:
        raise RuntimeError(f"Unable to load the LSTM weights: {error}") from error
    model.eval()
    return model, checkpoint


def predict_lstm_image(image):
    model, checkpoint = load_lstm_model()
    config = validate_lstm_config(checkpoint["config"])
    tensor = preprocess_recurrent_image(
        image,
        config["image_size"],
        config["sequence_length"],
        config["feature_dim"],
    )
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1).squeeze(0).tolist()
    class_names = checkpoint["class_names"]
    best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {
        "predicted_class": class_names[best_index],
        "confidence": probabilities[best_index],
        "probabilities": [
            {"class_name": name, "probability": probability}
            for name, probability in zip(class_names, probabilities)
        ],
    }


def evaluate_lstm_model():
    model, checkpoint = load_lstm_model()
    config = validate_lstm_config(checkpoint["config"])
    class_names, _, val_loader, invalid_images = _dataset_loaders(
        config,
        include_training=False,
        expected_class_names=checkpoint["class_names"],
    )
    loss_function = nn.CrossEntropyLoss()
    expected, predicted = [], []
    loss_total = 0.0
    seen = 0
    with torch.inference_mode():
        for images, labels in val_loader:
            logits = model(images)
            loss = loss_function(logits, labels)
            predictions = logits.argmax(dim=1)
            loss_total += loss.item() * labels.size(0)
            expected.extend(labels.tolist())
            predicted.extend(predictions.tolist())
            seen += labels.size(0)
    result = _calculate_metrics(
        expected, predicted, class_names, loss_total / seen
    )
    result.update({
        "training_time": checkpoint["elapsed_seconds"],
        "invalid_images": invalid_images,
    })
    return result
