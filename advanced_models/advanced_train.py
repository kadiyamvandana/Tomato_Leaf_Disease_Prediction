"""Training, evaluation, checkpointing, and prediction for transfer models."""

import json
import os
import pickle
import random
import time

import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from advanced_models import MODEL_SPECS, build_model
from advanced_models.recurrent_features import (
    RecurrentImageDataset,
    preprocess_recurrent_image,
)
from dataset_service import PROJECT_ROOT, verified_image_paths

MODEL_DIRECTORY = PROJECT_ROOT / "models"
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)
DEFAULT_CONFIG = {
    "epochs": 5,
    "batch_size": 16,
    "learning_rate": 0.0001,
    "image_size": 224,
    "optimizer": "AdamW",
    "num_workers": 0,
    "training_mode": "full",
    "quick_samples": 1000,
}
CONVNEXT_DEFAULT_CONFIG = {
    **DEFAULT_CONFIG,
    "epochs": 3,
    "batch_size": 32,
    "num_workers": 2,
    "freeze_backbone": True,
    "early_stopping": False,
    "early_stopping_patience": 3,
}
RESNEXT_DEFAULT_CONFIG = {
    **DEFAULT_CONFIG,
    "epochs": 50,
    "batch_size": 32,
    "learning_rate": 0.001,
    "num_workers": 2,
    "image_size": 224,
    "freeze_backbone": True,
    "early_stopping": True,
    "early_stopping_patience": 3,
    "time_budget_minutes": 15,
}
OPTIMIZED_CNN_MODEL_KEYS = ("convnext_tiny", "resnext50")
RESNET_DEFAULT_CONFIG = {
    **DEFAULT_CONFIG,
    "epochs": 2,
    "batch_size": 32,
    "learning_rate": 0.001,
    "image_size": 96,
    "num_workers": 2,
}
RECURRENT_MODEL_KEYS = ("rnn", "gru")
RNN_DEFAULT_CONFIG = {
    "epochs": 5,
    "batch_size": 32,
    "learning_rate": 0.001,
    "image_size": 64,
    "num_workers": 2,
    "cpu_threads": min(4, os.cpu_count() or 1),
    "sequence_length": 16,
    "feature_dim": 128,
    "hidden_size": 64,
    "num_layers": 1,
    "dropout": 0.25,
    "early_stopping_patience": 3,
    "lr_scheduler_patience": 1,
}


def checkpoint_path(model_key):
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown advanced model: {model_key}")
    return MODEL_DIRECTORY / f"{model_key}.pth"


def validate_config(config):
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise ValueError("Training configuration must be an object.")
    result = {**DEFAULT_CONFIG, **config}
    if isinstance(result["epochs"], bool) or not isinstance(
        result["epochs"], int
    ) or not 1 <= result["epochs"] <= 50:
        raise ValueError("Epochs must be between 1 and 50.")
    if isinstance(result["batch_size"], bool) or not isinstance(
        result["batch_size"], int
    ) or not 1 <= result["batch_size"] <= 64:
        raise ValueError("Batch size must be between 1 and 64.")
    if isinstance(result["image_size"], bool) or not isinstance(
        result["image_size"], int
    ) or not 64 <= result["image_size"] <= 512:
        raise ValueError("Image size must be between 64 and 512.")
    if isinstance(result["learning_rate"], bool) or not isinstance(
        result["learning_rate"], (int, float)
    ) or not 0.000001 <= result["learning_rate"] <= 0.1:
        raise ValueError("Learning rate must be between 0.000001 and 0.1.")
    if result["optimizer"] not in ("Adam", "AdamW"):
        raise ValueError("Optimizer must be Adam or AdamW.")
    if isinstance(result["num_workers"], bool) or not isinstance(
        result["num_workers"], int
    ) or not 0 <= result["num_workers"] <= 8:
        raise ValueError("DataLoader workers must be between 0 and 8.")
    if result["training_mode"] not in ("quick", "full"):
        raise ValueError("Training mode must be quick or full.")
    if isinstance(result["quick_samples"], bool) or not isinstance(
        result["quick_samples"], int
    ) or not 1 <= result["quick_samples"] <= 5000:
        raise ValueError("Quick training samples must be between 1 and 5000.")
    if "hidden_size" in result and (
        isinstance(result["hidden_size"], bool)
        or not isinstance(result["hidden_size"], int)
        or not 16 <= result["hidden_size"] <= 1024
    ):
        raise ValueError("Hidden size must be an integer between 16 and 1024.")
    if "num_layers" in result and (
        isinstance(result["num_layers"], bool)
        or not isinstance(result["num_layers"], int)
        or not 1 <= result["num_layers"] <= 4
    ):
        raise ValueError("RNN layers must be an integer between 1 and 4.")
    if "sequence_length" in result and (
        isinstance(result["sequence_length"], bool)
        or not isinstance(result["sequence_length"], int)
        or not 1 <= result["sequence_length"] <= 256
    ):
        raise ValueError("Sequence length must be an integer between 1 and 256.")
    if "feature_dim" in result and (
        isinstance(result["feature_dim"], bool)
        or not isinstance(result["feature_dim"], int)
        or not 16 <= result["feature_dim"] <= 512
    ):
        raise ValueError("Feature dimension must be an integer between 16 and 512.")
    if "cpu_threads" in result and (
        isinstance(result["cpu_threads"], bool)
        or not isinstance(result["cpu_threads"], int)
        or not 1 <= result["cpu_threads"] <= (os.cpu_count() or 1)
    ):
        raise ValueError(
            f"CPU threads must be between 1 and {os.cpu_count() or 1}."
        )
    for key, label in (
        ("early_stopping_patience", "Early-stopping patience"),
        ("lr_scheduler_patience", "Scheduler patience"),
    ):
        if key in result and (
            isinstance(result[key], bool)
            or not isinstance(result[key], int)
            or not 1 <= result[key] <= 20
        ):
            raise ValueError(f"{label} must be between 1 and 20.")
    if "time_budget_minutes" in result and (
        isinstance(result["time_budget_minutes"], bool)
        or not isinstance(result["time_budget_minutes"], int)
        or not 1 <= result["time_budget_minutes"] <= 180
    ):
        raise ValueError("The training time budget must be between 1 and 180 minutes.")
    if "dropout" in result and (
        isinstance(result["dropout"], bool)
        or not isinstance(result["dropout"], (int, float))
        or not 0 <= result["dropout"] <= 0.8
    ):
        raise ValueError("Dropout must be between 0 and 0.8.")
    for key in ("freeze_backbone", "early_stopping"):
        if key in result and not isinstance(result[key], bool):
            raise ValueError(f"{key.replace('_', ' ').capitalize()} must be a boolean.")
    result["learning_rate"] = float(result["learning_rate"])
    return result


def validate_training_config(model_key, config=None):
    """Apply model-specific defaults and training-mode constraints."""
    options = dict(config or {})
    if model_key == "resnext50":
        options = {**RESNEXT_DEFAULT_CONFIG, **options}
        if options.get("training_mode") != "full":
            raise ValueError("ResNeXt training must use the complete training dataset.")
        options.update(
            optimizer="AdamW",
            freeze_backbone=True,
            early_stopping=True,
        )
    elif model_key == "resnet50":
        options = {**RESNET_DEFAULT_CONFIG, **options}
    elif model_key in RECURRENT_MODEL_KEYS:
        options = {**RNN_DEFAULT_CONFIG, **options}
    elif model_key in OPTIMIZED_CNN_MODEL_KEYS:
        defaults = (
            CONVNEXT_DEFAULT_CONFIG
            if model_key == "convnext_tiny"
            else RESNEXT_DEFAULT_CONFIG
        )
        options = {**defaults, **options}
        if options.get("training_mode") == "quick":
            options.update(
                epochs=3,
                batch_size=32,
                image_size=128,
                freeze_backbone=True,
            )
            if model_key == "convnext_tiny":
                options["early_stopping"] = False
    result = validate_config(options)
    if model_key == "resnext50" and result["epochs"] < 2:
        raise ValueError("ResNeXt training needs at least two epochs for both stages.")
    if model_key in OPTIMIZED_CNN_MODEL_KEYS:
        result["pretrained"] = True
    return result


def _cpu_thread_count(model_key, num_workers):
    thread_limit = 8 if model_key == "convnext_tiny" else 4
    available_threads = max(1, (os.cpu_count() or 1) // (num_workers + 1))
    return min(thread_limit, available_threads)


def _estimate_remaining_seconds(
    stage,
    epoch,
    batch,
    epochs,
    train_batches,
    val_batches,
    train_batch_average,
    val_batch_average,
):
    if epoch > epochs:
        return 0.0
    remaining_epochs = max(0, epochs - epoch)
    if stage == "training":
        remaining_train_batches = (
            max(0, train_batches - batch) + remaining_epochs * train_batches
        )
        remaining_val_batches = val_batches * (remaining_epochs + 1)
    elif stage == "validating":
        remaining_train_batches = remaining_epochs * train_batches
        remaining_val_batches = (
            max(0, val_batches - batch) + remaining_epochs * val_batches
        )
    else:
        return None

    fallback_average = train_batch_average or val_batch_average
    train_average = train_batch_average or fallback_average
    val_average = val_batch_average or fallback_average
    if not train_average and not val_average:
        return None
    return (
        remaining_train_batches * train_average
        + remaining_val_batches * val_average
    )


class ImagePathDataset(Dataset):
    """Decode images lazily, with optional per-worker resized-image caching."""

    def __init__(self, paths, labels, config, training=False, cache_resized=False):
        self.paths = paths
        self.labels = labels
        image_size = config["image_size"]
        self.cache_resized = cache_resized
        self.image_cache = {}
        self.resize = transforms.Resize((image_size, image_size))
        self.to_tensor = transforms.PILToTensor()
        augmentation = []
        if training:
            augmentation = [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(12),
                transforms.ColorJitter(
                    brightness=0.12, contrast=0.12, saturation=0.12
                ),
            ]
        if cache_resized:
            self.augmentation = transforms.Compose(augmentation)
            self.normalize = transforms.Normalize(IMAGE_MEAN, IMAGE_STD)
            return
        pipeline = [transforms.Resize((image_size, image_size))]
        pipeline.extend(augmentation)
        pipeline.extend([
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ])
        self.transform = transforms.Compose(pipeline)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        if self.cache_resized:
            image = self.image_cache.get(index)
            if image is None:
                with Image.open(self.paths[index]) as source:
                    image = self.to_tensor(self.resize(source.convert("RGB")))
                self.image_cache[index] = image
            image = self.augmentation(image)
            image = image.to(dtype=torch.float32).div_(255.0)
            return self.normalize(image), self.labels[index]
        with Image.open(self.paths[index]) as source:
            image = source.convert("RGB")
            return self.transform(image), self.labels[index]


def _dataset_loaders(
    config,
    progress_callback=None,
    include_training=True,
    expected_class_names=None,
    model_key=None,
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
    if include_training and not train_paths:
        raise RuntimeError("The training split has no readable images.")
    if not val_paths:
        raise RuntimeError("The validation split has no readable images.")
    if model_key in RECURRENT_MODEL_KEYS and len(class_names) != 10:
        raise RuntimeError(
            f"The {model_key.upper()} classifier requires 10 disease classes; "
            f"found {len(class_names)}."
        )

    if include_training and config["training_mode"] == "quick":
        sample_count = min(config["quick_samples"], len(train_paths))
        selected = sorted(random.Random(1337).sample(range(len(train_paths)), sample_count))
        train_paths = [train_paths[index] for index in selected]
        train_labels = [train_labels[index] for index in selected]

    num_workers = config["num_workers"]
    loader_options = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_options["persistent_workers"] = True
        loader_options["prefetch_factor"] = 2
    train_loader = None
    if include_training:
        recurrent_dataset = (
            lambda paths, labels, training=False: RecurrentImageDataset(
                paths,
                labels,
                config["image_size"],
                config["sequence_length"],
                config["feature_dim"],
            )
        )
        train_loader = DataLoader(
            recurrent_dataset(train_paths, train_labels, training=True)
            if model_key in RECURRENT_MODEL_KEYS
            else ImagePathDataset(
                    train_paths,
                    train_labels,
                    config,
                    training=True,
                    cache_resized=model_key == "resnet50",
                ),
            batch_size=config["batch_size"],
            shuffle=True,
            **loader_options,
        )
    val_loader = DataLoader(
        RecurrentImageDataset(
            val_paths,
            val_labels,
            config["image_size"],
            config["sequence_length"],
            config["feature_dim"],
        )
        if model_key in RECURRENT_MODEL_KEYS
        else ImagePathDataset(
            val_paths,
            val_labels,
            config,
            cache_resized=model_key == "resnet50",
        ),
        batch_size=config["batch_size"],
        shuffle=False,
        **loader_options,
    )
    return class_names, train_loader, val_loader, invalid_images


def _metrics(expected, predicted, class_names, val_loss):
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
    macro = report["macro avg"]
    return {
        "accuracy": accuracy_score(expected, predicted),
        "precision": macro["precision"],
        "recall": macro["recall"],
        "f1_score": macro["f1-score"],
        "val_loss": val_loss,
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


def _resnext_features(model, images):
    features = model.maxpool(model.relu(model.bn1(model.conv1(images))))
    features = model.layer1(features)
    features = model.layer2(features)
    features = model.layer3(features)
    features = model.layer4(features)
    return torch.flatten(model.avgpool(features), 1)


def _time_budget_reached(started_at, budget_seconds):
    return time.perf_counter() - started_at >= budget_seconds


def _train_resnext_model(config, progress_callback=None):
    if torch.cuda.is_available():
        device = torch.device("cuda")
        cpu_threads = None
        use_amp = True
    else:
        device = torch.device("cpu")
        cpu_threads = _cpu_thread_count("resnext50", config["num_workers"])
        torch.set_num_threads(cpu_threads)
        use_amp = False

    configured_batch_size = config["batch_size"]
    effective_batch_size = (
        configured_batch_size if device.type == "cuda"
        else min(configured_batch_size, 16)
    )
    config = {
        **config,
        "requested_batch_size": configured_batch_size,
        "batch_size": effective_batch_size,
        "pretrained": True,
    }
    class_names, train_loader, val_loader, invalid_images = _dataset_loaders(
        config,
        progress_callback=progress_callback,
        model_key="resnext50",
    )

    if progress_callback:
        progress_callback({
            "stage": "initializing",
            "device": device.type,
            "cpu_threads": cpu_threads,
        })
    model = build_model("resnext50", len(class_names), pretrained=True).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True

    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True

    learning_rate = config["learning_rate"]
    optimizer = torch.optim.AdamW(model.fc.parameters(), lr=learning_rate)
    scheduler = None
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    loss_function = nn.CrossEntropyLoss()
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }
    train_samples = len(train_loader.dataset)
    val_samples = len(val_loader.dataset)
    train_batches = len(train_loader)
    val_batches = len(val_loader)
    total_samples = config["epochs"] * (train_samples + val_samples)
    samples_processed = 0
    path = checkpoint_path("resnext50")
    training_path = path.with_name(f"{path.stem}.training{path.suffix}")
    existing_metadata = read_checkpoint_metadata("resnext50") if path.is_file() else None
    existing_accuracy = (
        float(existing_metadata.get("best_val_accuracy") or -1.0)
        if existing_metadata else -1.0
    )
    existing_loss = (
        (existing_metadata.get("evaluation") or {}).get("val_loss", float("inf"))
        if existing_metadata else float("inf")
    )
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    best_evaluation = None
    best_checkpoint = None
    epochs_without_improvement = 0
    stopped_early = False
    stopped_time_budget = False
    latest_epoch_seconds = 0.0
    started_at = time.perf_counter()
    use_channels_last = device.type == "cuda"
    pin_memory = device.type == "cuda"

    def elapsed_seconds():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter() - started_at

    def update_progress(values):
        if not progress_callback:
            return
        elapsed = elapsed_seconds()
        remaining = max(0, total_samples - samples_processed)
        estimated_remaining = (
            elapsed * remaining / samples_processed if samples_processed else None
        )
        progress_callback({
            **values,
            "device": device.type,
            "cpu_threads": cpu_threads,
            "elapsed_seconds": elapsed,
            "epoch_seconds": latest_epoch_seconds,
            "train_samples": train_samples,
            "val_samples": val_samples,
            "samples_processed": samples_processed,
            "total_samples": total_samples,
            "effective_batch_size": effective_batch_size,
            "estimated_remaining_seconds": estimated_remaining,
            "training_mode": "full",
            "config": config,
            "history": {key: values[:] for key, values in history.items()},
            **(
                {"best_val_accuracy": best_val_accuracy}
                if best_val_accuracy >= 0 else {}
            ),
        })

    def transfer(images, labels):
        return (
            images.to(
                device,
                non_blocking=pin_memory,
                memory_format=(
                    torch.channels_last if use_channels_last
                    else torch.contiguous_format
                ),
            ),
            labels.to(device, non_blocking=pin_memory),
        )

    try:
        for epoch in range(1, config["epochs"] + 1):
            epoch_started_at = time.perf_counter()
            stage_one = epoch == 1
            model.eval()
            if stage_one:
                model.fc.train()
                training_phase = "stage_1_classifier"
            else:
                if epoch == 2:
                    for parameter in model.layer4.parameters():
                        parameter.requires_grad = True
                    optimizer = torch.optim.AdamW(
                        [
                            {
                                "params": model.layer4.parameters(),
                                "lr": learning_rate * 0.01,
                            },
                            {
                                "params": model.fc.parameters(),
                                "lr": learning_rate * 0.1,
                            },
                        ],
                    )
                    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                        optimizer,
                        mode="min",
                        factor=0.5,
                        patience=1,
                    )
                model.layer4.train()
                model.fc.train()
                training_phase = "stage_2_finetuning"

            train_loss_total = 0.0
            train_correct = 0
            train_seen = 0
            update_progress({
                "stage": "training",
                "training_phase": training_phase,
                "epoch": epoch,
                "batch": 0,
                "batches": train_batches,
                "train_batches": train_batches,
                "val_batches": val_batches,
                "history": history,
            })
            for batch_index, (images, labels) in enumerate(train_loader, start=1):
                images, labels = transfer(images, labels)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=use_amp):
                    if stage_one:
                        with torch.no_grad():
                            features = _resnext_features(model, images)
                        logits = model.fc(features)
                    else:
                        logits = model(images)
                    loss = loss_function(logits, labels)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                train_loss_total += loss.item() * labels.size(0)
                train_correct += (logits.argmax(dim=1) == labels).sum().item()
                train_seen += labels.size(0)
                samples_processed += labels.size(0)
                update_progress({
                    "stage": "training",
                    "training_phase": training_phase,
                    "epoch": epoch,
                    "batch": batch_index,
                    "batches": train_batches,
                    "train_batches": train_batches,
                    "val_batches": val_batches,
                    "train_loss": train_loss_total / train_seen,
                    "train_accuracy": train_correct / train_seen,
                })

            model.eval()
            val_loss_total = 0.0
            val_correct = 0
            val_seen = 0
            expected, predicted = [], []
            update_progress({
                "stage": "validating",
                "training_phase": training_phase,
                "epoch": epoch,
                "batch": 0,
                "batches": val_batches,
                "train_batches": train_batches,
                "val_batches": val_batches,
                "train_loss": train_loss_total / train_seen,
                "train_accuracy": train_correct / train_seen,
            })
            with torch.inference_mode():
                for batch_index, (images, labels) in enumerate(val_loader, start=1):
                    images, labels = transfer(images, labels)
                    with torch.autocast(device_type=device.type, enabled=use_amp):
                        if stage_one:
                            logits = model.fc(_resnext_features(model, images))
                        else:
                            logits = model(images)
                        loss = loss_function(logits, labels)
                    batch_predictions = logits.argmax(dim=1)
                    val_loss_total += loss.item() * labels.size(0)
                    val_correct += (batch_predictions == labels).sum().item()
                    val_seen += labels.size(0)
                    samples_processed += labels.size(0)
                    expected.extend(labels.cpu().tolist())
                    predicted.extend(batch_predictions.cpu().tolist())
                    update_progress({
                        "stage": "validating",
                        "training_phase": training_phase,
                        "epoch": epoch,
                        "batch": batch_index,
                        "batches": val_batches,
                        "train_batches": train_batches,
                        "val_batches": val_batches,
                        "train_loss": train_loss_total / train_seen,
                        "train_accuracy": train_correct / train_seen,
                        "val_loss": val_loss_total / val_seen,
                        "val_accuracy": val_correct / val_seen,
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
            if scheduler is not None:
                scheduler.step(metrics["val_loss"])
            improved = (
                metrics["val_accuracy"] > best_val_accuracy
                or (
                    metrics["val_accuracy"] == best_val_accuracy
                    and metrics["val_loss"] < best_val_loss
                )
            )
            if improved:
                best_val_accuracy = metrics["val_accuracy"]
                best_val_loss = metrics["val_loss"]
                epochs_without_improvement = 0
                best_evaluation = _metrics(
                    expected, predicted, class_names, best_val_loss
                )
                best_checkpoint = {
                    "format_version": 1,
                    "model_key": "resnext50",
                    "state_dict": {
                        key: value.detach().cpu().clone()
                        for key, value in model.state_dict().items()
                    },
                    "class_names": class_names,
                    "class_to_idx": {
                        name: index for index, name in enumerate(class_names)
                    },
                    "history": {key: values[:] for key, values in history.items()},
                    "best_val_accuracy": best_val_accuracy,
                    "elapsed_seconds": elapsed_seconds(),
                    "invalid_images": invalid_images,
                    "config": config,
                    "evaluation": best_evaluation,
                    "epochs_completed": epoch,
                    "device": device.type,
                    "cpu_threads": cpu_threads,
                }
                _save_checkpoint(training_path, best_checkpoint)
            else:
                epochs_without_improvement += 1

            latest_epoch_seconds = time.perf_counter() - epoch_started_at
            elapsed = elapsed_seconds()
            budget_seconds = config["time_budget_minutes"] * 60
            if epoch < config["epochs"] and _time_budget_reached(
                started_at, budget_seconds
            ):
                stopped_time_budget = True
            elif (
                epoch < config["epochs"]
                and epochs_without_improvement >= config["early_stopping_patience"]
            ):
                stopped_early = True

            update_progress({
                **metrics,
                "stage": "training",
                "training_phase": training_phase,
                "epoch": epoch,
                "batch": train_batches,
                "batches": train_batches,
                "train_batches": train_batches,
                "val_batches": val_batches,
                "history": history,
                "learning_rate": optimizer.param_groups[-1]["lr"],
                "stopped_time_budget": stopped_time_budget,
                "stopped_early": stopped_early,
            })
            if stopped_time_budget or stopped_early:
                break

        if best_checkpoint is None:
            raise RuntimeError("ResNeXt training did not produce a validation checkpoint.")

        run_best_accuracy = best_val_accuracy
        run_best_loss = best_val_loss
        keep_existing = (
            existing_metadata is not None
            and (
                existing_accuracy > run_best_accuracy
                or (
                    existing_accuracy == run_best_accuracy
                    and existing_loss <= run_best_loss
                )
            )
        )
        if keep_existing:
            best_val_accuracy = existing_accuracy
            best_evaluation = existing_metadata.get("evaluation")
        else:
            best_checkpoint.update({
                "history": {key: values[:] for key, values in history.items()},
                "best_val_accuracy": run_best_accuracy,
                "elapsed_seconds": elapsed_seconds(),
                "evaluation": best_evaluation,
                "config": config,
                "device": device.type,
                "cpu_threads": cpu_threads,
                "train_samples": train_samples,
                "val_samples": val_samples,
                "samples_processed": samples_processed,
                "total_samples": total_samples,
                "epochs_completed": len(history["train_loss"]),
                "stopped_early": stopped_early,
                "stopped_time_budget": stopped_time_budget,
                "completion_reason": (
                    "time_budget_exceeded" if stopped_time_budget
                    else "early_stopping" if stopped_early
                    else "completed"
                ),
                "sample_elapsed_seconds": elapsed_seconds(),
                "effective_batch_size": effective_batch_size,
                "epoch_seconds": latest_epoch_seconds,
                "estimated_remaining_seconds": max(
                    0.0,
                    config["time_budget_minutes"] * 60 - elapsed_seconds(),
                ) if stopped_time_budget else 0.0,
            })
            _save_checkpoint(training_path, best_checkpoint)
            training_path.replace(path)
            training_path.with_suffix(".json").replace(path.with_suffix(".json"))

        elapsed = elapsed_seconds()
        completion_reason = (
            "time_budget_exceeded" if stopped_time_budget
            else "early_stopping" if stopped_early
            else "completed"
        )
        if progress_callback:
            progress_callback({
                "stage": "saving_checkpoint",
                "training_phase": "completed",
                "epoch": len(history["train_loss"]),
                "epochs_completed": len(history["train_loss"]),
                "stopped_time_budget": stopped_time_budget,
                "stopped_early": stopped_early,
                "completion_reason": completion_reason,
                "elapsed_seconds": elapsed,
                "epoch_seconds": latest_epoch_seconds,
                "device": device.type,
                "cpu_threads": cpu_threads,
                "config": config,
                "training_mode": "full",
                "effective_batch_size": effective_batch_size,
                "train_samples": train_samples,
                "val_samples": val_samples,
                "samples_processed": samples_processed,
                "total_samples": total_samples,
                "estimated_remaining_seconds": 0.0,
                "history": history,
                "best_val_accuracy": best_val_accuracy,
            })
        return {
            "history": history,
            "best_val_accuracy": best_val_accuracy,
            "elapsed_seconds": elapsed,
            "invalid_images": invalid_images,
            "config": config,
            "evaluation": best_evaluation,
            "model_path": str(path),
            "device": device.type,
            "cpu_threads": cpu_threads,
            "train_samples": train_samples,
            "val_samples": val_samples,
            "samples_processed": samples_processed,
            "total_samples": total_samples,
            "epochs_completed": len(history["train_loss"]),
            "stopped_early": stopped_early,
            "stopped_time_budget": stopped_time_budget,
            "completion_reason": completion_reason,
            "epoch_seconds": latest_epoch_seconds,
            "sample_elapsed_seconds": elapsed,
            "effective_batch_size": effective_batch_size,
            "estimated_remaining_seconds": 0.0,
        }
    finally:
        for temporary_path in (training_path, training_path.with_suffix(".json")):
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def train_advanced_model(model_key, config=None, progress_callback=None):
    """Train a pretrained architecture and persist its best validation checkpoint."""
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown advanced model: {model_key}")
    config = validate_training_config(model_key, config)
    if model_key == "resnext50":
        return _train_resnext_model(config, progress_callback)
    if torch.cuda.is_available():
        device = torch.device("cuda")
        cpu_threads = None
    else:
        if model_key in OPTIMIZED_CNN_MODEL_KEYS:
            cpu_threads = _cpu_thread_count(model_key, config["num_workers"])
            torch.set_num_threads(cpu_threads)
        elif model_key in RECURRENT_MODEL_KEYS:
            cpu_threads = config["cpu_threads"]
            torch.set_num_threads(config["cpu_threads"])
        elif model_key == "resnet50":
            cpu_threads = min(4, os.cpu_count() or 1)
            torch.set_num_threads(min(4, os.cpu_count() or 1))
        else:
            cpu_threads = min(4, os.cpu_count() or 1)
        device = torch.device("cpu")
    started_at = time.perf_counter()
    if progress_callback:
        progress_callback({
            "stage": "checking_dataset",
            "checked": 0,
            "total": 0,
            "device": device.type,
            "cpu_threads": cpu_threads,
            "elapsed_seconds": 0.0,
        })
    class_names, train_loader, val_loader, invalid_images = _dataset_loaders(
        config,
        progress_callback=progress_callback,
        model_key=model_key,
    )
    if model_key not in (
        OPTIMIZED_CNN_MODEL_KEYS + RECURRENT_MODEL_KEYS + ("resnet50",)
    ):
        started_at = time.perf_counter()
        if device.type == "cpu":
            torch.set_num_threads(min(4, os.cpu_count() or 1))
    if progress_callback:
        progress_callback({"stage": "initializing"})

    if progress_callback:
        progress_callback({
            "stage": "initializing",
            "device": device.type,
            "cpu_threads": cpu_threads,
        })
    model_options = (
        {
            "image_size": config["image_size"],
            "sequence_length": config["sequence_length"],
            "feature_dim": config["feature_dim"],
            "hidden_size": config["hidden_size"],
            "num_layers": config["num_layers"],
            "dropout": config["dropout"],
        }
        if model_key in RECURRENT_MODEL_KEYS
        else {}
    )
    model = build_model(
        model_key,
        len(class_names),
        pretrained=True,
        **model_options,
    ).to(device)
    if model_key in OPTIMIZED_CNN_MODEL_KEYS and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    if model_key == "resnet50":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.fc.parameters():
            parameter.requires_grad = True
        trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        if not trainable_parameters:
            raise RuntimeError("ResNet18 classifier has no trainable parameters.")
    elif model_key in OPTIMIZED_CNN_MODEL_KEYS and config["freeze_backbone"]:
        for parameter in model.parameters():
            parameter.requires_grad = False
        classifier = (
            model.classifier
            if model_key == "convnext_tiny"
            else model.fc
        )
        for parameter in classifier.parameters():
            parameter.requires_grad = True
        trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
    else:
        trainable_parameters = model.parameters()
    optimizer_class = torch.optim.Adam if config["optimizer"] == "Adam" else torch.optim.AdamW
    optimizer = optimizer_class(trainable_parameters, lr=config["learning_rate"])
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=config["lr_scheduler_patience"],
        )
        if model_key in RECURRENT_MODEL_KEYS
        else None
    )
    loss_function = nn.CrossEntropyLoss()
    use_amp = (
        model_key == "resnet50" and device.type == "cuda"
    ) or (
        model_key in OPTIMIZED_CNN_MODEL_KEYS
        and device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 7
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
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
    path = checkpoint_path(model_key)
    training_path = path.with_name(f"{path.stem}.training{path.suffix}")
    train_samples = len(train_loader.dataset)
    val_samples = len(val_loader.dataset)
    train_batches = len(train_loader)
    val_batches = len(val_loader)
    total_samples = config["epochs"] * (train_samples + val_samples)
    samples_processed = 0
    sample_started_at = None
    train_batch_seconds_total = 0.0
    train_batch_count = 0
    val_batch_seconds_total = 0.0
    val_batch_count = 0
    effective_batch_size = config["batch_size"]
    training_warning = None
    best_checkpoint = None
    if progress_callback:
        progress_callback({
            "stage": "training",
            "epoch": 0,
            "batch": 0,
            "batches": train_batches,
            "train_batches": train_batches,
            "val_batches": val_batches,
            "history": {key: values[:] for key, values in history.items()},
            "elapsed_seconds": time.perf_counter() - started_at,
            "device": device.type,
            "cpu_threads": cpu_threads,
            "train_samples": train_samples,
            "val_samples": val_samples,
            "samples_processed": 0,
            "total_samples": total_samples,
            "training_mode": config["training_mode"],
        })

    try:
        for epoch in range(1, config["epochs"] + 1):
            epochs_completed = epoch
            epoch_started_at = time.perf_counter()
            if model_key == "resnet50":
                model.eval()
                model.fc.train()
            elif model_key in OPTIMIZED_CNN_MODEL_KEYS and config["freeze_backbone"]:
                model.eval()
                (model.classifier if model_key == "convnext_tiny" else model.fc).train()
            else:
                model.train()
            train_loss_total = 0.0
            train_correct = 0
            train_seen = 0
            if progress_callback:
                progress_callback({
                    "stage": "training",
                    "epoch": epoch,
                    "batch": 0,
                    "batches": train_batches,
                    "train_batches": train_batches,
                    "val_batches": val_batches,
                    "device": device.type,
                    "cpu_threads": cpu_threads,
                    "elapsed_seconds": time.perf_counter() - started_at,
                    "estimated_remaining_seconds": _estimate_remaining_seconds(
                        "training",
                        epoch,
                        0,
                        config["epochs"],
                        train_batches,
                        val_batches,
                        train_batch_seconds_total / train_batch_count
                        if train_batch_count else 0.0,
                        val_batch_seconds_total / val_batch_count
                        if val_batch_count else 0.0,
                    ),
                })
            train_batch_started_at = time.perf_counter()
            for batch_index, (images, labels) in enumerate(train_loader, start=1):
                offset = 0
                while offset < labels.size(0):
                    chunk_size = (
                        min(effective_batch_size, labels.size(0) - offset)
                        if model_key in OPTIMIZED_CNN_MODEL_KEYS
                        else labels.size(0) - offset
                    )
                    optimizer.zero_grad(set_to_none=True)
                    logits = None
                    loss = None
                    batch_images = None
                    batch_labels = None
                    try:
                        batch_images = images[offset:offset + chunk_size].to(
                            device,
                            non_blocking=device.type == "cuda",
                            memory_format=(
                                torch.channels_last
                                if model_key in OPTIMIZED_CNN_MODEL_KEYS
                                and device.type == "cuda"
                                else torch.contiguous_format
                            ),
                        )
                        batch_labels = labels[offset:offset + chunk_size].to(
                            device, non_blocking=device.type == "cuda"
                        )
                        with torch.autocast(device_type=device.type, enabled=use_amp):
                            logits = model(batch_images)
                            loss = loss_function(logits, batch_labels)
                        if scaler is not None:
                            scaler.scale(loss).backward()
                        else:
                            loss.backward()
                    except torch.cuda.OutOfMemoryError as error:
                        optimizer.zero_grad(set_to_none=True)
                        del logits, loss, batch_images, batch_labels
                        if (
                            model_key not in OPTIMIZED_CNN_MODEL_KEYS
                            or device.type != "cuda"
                            or chunk_size <= 1
                        ):
                            model_title = MODEL_SPECS[model_key]["title"]
                            raise RuntimeError(
                                f"Insufficient CUDA memory to train {model_title} even "
                                f"with batch size {chunk_size}. Select a smaller "
                                "batch size or use a GPU with more memory."
                            ) from error
                        effective_batch_size = max(1, chunk_size // 2)
                        training_warning = (
                            f"CUDA ran out of memory; {MODEL_SPECS[model_key]['title']} "
                            "reduced the effective "
                            f"batch size from {config['batch_size']} to "
                            f"{effective_batch_size}. The configured batch size "
                            "remains unchanged."
                        )
                        torch.backends.cudnn.benchmark = False
                        torch.cuda.empty_cache()
                        if progress_callback:
                            progress_callback({
                                "stage": "training",
                                "epoch": epoch,
                                "batch": batch_index - 1,
                                "batches": train_batches,
                                "train_batches": train_batches,
                                "val_batches": val_batches,
                                "device": device.type,
                                "cpu_threads": cpu_threads,
                                "warning": training_warning,
                                "effective_batch_size": effective_batch_size,
                            })
                        continue

                    try:
                        if scaler is not None:
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            optimizer.step()
                    except torch.cuda.OutOfMemoryError as error:
                        raise RuntimeError(
                            "CUDA ran out of memory while updating "
                            f"{MODEL_SPECS[model_key]['title']} optimizer state. "
                            "Lower the configured batch size or use a GPU with "
                            "more available memory, then restart training."
                        ) from error
                    train_loss_total += loss.item() * batch_labels.size(0)
                    train_correct += (logits.argmax(dim=1) == batch_labels).sum().item()
                    train_seen += batch_labels.size(0)
                    if sample_started_at is None:
                        sample_started_at = time.perf_counter()
                    samples_processed += batch_labels.size(0)
                    offset += chunk_size
                batch_seconds = time.perf_counter() - train_batch_started_at
                train_batch_seconds_total += batch_seconds
                train_batch_count += 1
                train_batch_average = train_batch_seconds_total / train_batch_count
                val_batch_average = (
                    val_batch_seconds_total / val_batch_count
                    if val_batch_count else 0.0
                )
                estimated_remaining_seconds = _estimate_remaining_seconds(
                    "training",
                    epoch,
                    batch_index,
                    config["epochs"],
                    train_batches,
                    val_batches,
                    train_batch_average,
                    val_batch_average,
                )
                if progress_callback:
                    progress_callback({
                        "stage": "training",
                        "epoch": epoch,
                        "batch": batch_index,
                        "batches": train_batches,
                        "train_batches": train_batches,
                        "val_batches": val_batches,
                        "train_loss": train_loss_total / train_seen,
                        "train_accuracy": train_correct / train_seen,
                        "device": device.type,
                        "elapsed_seconds": time.perf_counter() - started_at,
                        "epoch_seconds": time.perf_counter() - epoch_started_at,
                        "train_samples": train_samples,
                        "val_samples": val_samples,
                        "samples_processed": samples_processed,
                        "total_samples": total_samples,
                        "sample_elapsed_seconds": time.perf_counter() - sample_started_at,
                        "batch_seconds": batch_seconds,
                        "estimated_remaining_seconds": estimated_remaining_seconds,
                        "effective_batch_size": effective_batch_size,
                        "warning": training_warning,
                    })
                train_batch_started_at = time.perf_counter()

            model.eval()
            val_loss_total = 0.0
            val_correct = 0
            val_seen = 0
            expected, predicted = [], []
            if progress_callback:
                progress_callback({
                    "stage": "validating",
                    "epoch": epoch,
                    "batch": 0,
                    "batches": val_batches,
                    "train_batches": train_batches,
                    "val_batches": val_batches,
                    "train_loss": train_loss_total / train_seen,
                    "train_accuracy": train_correct / train_seen,
                    "device": device.type,
                    "elapsed_seconds": time.perf_counter() - started_at,
                    "estimated_remaining_seconds": _estimate_remaining_seconds(
                        "validating",
                        epoch,
                        0,
                        config["epochs"],
                        train_batches,
                        val_batches,
                        train_batch_seconds_total / train_batch_count
                        if train_batch_count else 0.0,
                        val_batch_seconds_total / val_batch_count
                        if val_batch_count else 0.0,
                    ),
                })
            val_batch_started_at = time.perf_counter()
            with torch.inference_mode():
                for batch_index, (images, labels) in enumerate(val_loader, start=1):
                    offset = 0
                    while offset < labels.size(0):
                        chunk_size = (
                            min(effective_batch_size, labels.size(0) - offset)
                            if model_key in OPTIMIZED_CNN_MODEL_KEYS
                            else labels.size(0) - offset
                        )
                        logits = None
                        loss = None
                        batch_images = None
                        batch_labels = None
                        try:
                            batch_images = images[offset:offset + chunk_size].to(
                                device,
                                non_blocking=device.type == "cuda",
                                memory_format=(
                                    torch.channels_last
                                    if model_key in OPTIMIZED_CNN_MODEL_KEYS
                                    and device.type == "cuda"
                                    else torch.contiguous_format
                                ),
                            )
                            batch_labels = labels[offset:offset + chunk_size].to(
                                device, non_blocking=device.type == "cuda"
                            )
                            with torch.autocast(
                                device_type=device.type, enabled=use_amp
                            ):
                                logits = model(batch_images)
                                loss = loss_function(logits, batch_labels)
                        except torch.cuda.OutOfMemoryError as error:
                            del logits, loss, batch_images, batch_labels
                            if (
                                model_key not in OPTIMIZED_CNN_MODEL_KEYS
                                or device.type != "cuda"
                                or chunk_size <= 1
                            ):
                                raise RuntimeError(
                                    "Insufficient CUDA memory during validation "
                                    f"for {MODEL_SPECS[model_key]['title']} even "
                                    f"with batch size {chunk_size}. Select a smaller "
                                    "batch size or use a GPU with more memory."
                                ) from error
                            effective_batch_size = max(1, chunk_size // 2)
                            training_warning = (
                                f"CUDA ran out of memory during validation; "
                                f"{MODEL_SPECS[model_key]['title']} reduced the "
                                f"effective batch size to {effective_batch_size}. "
                                "The configured batch size remains unchanged."
                            )
                            torch.backends.cudnn.benchmark = False
                            torch.cuda.empty_cache()
                            if progress_callback:
                                progress_callback({
                                    "stage": "validating",
                                    "epoch": epoch,
                                    "batch": batch_index - 1,
                                    "batches": val_batches,
                                    "train_batches": train_batches,
                                    "val_batches": val_batches,
                                    "device": device.type,
                                    "warning": training_warning,
                                    "effective_batch_size": effective_batch_size,
                                })
                            continue
                        val_loss_total += loss.item() * batch_labels.size(0)
                        batch_predictions = logits.argmax(dim=1)
                        val_correct += (batch_predictions == batch_labels).sum().item()
                        val_seen += batch_labels.size(0)
                        samples_processed += batch_labels.size(0)
                        expected.extend(batch_labels.cpu().tolist())
                        predicted.extend(batch_predictions.cpu().tolist())
                        offset += chunk_size
                    batch_seconds = time.perf_counter() - val_batch_started_at
                    val_batch_seconds_total += batch_seconds
                    val_batch_count += 1
                    train_batch_average = train_batch_seconds_total / train_batch_count
                    val_batch_average = val_batch_seconds_total / val_batch_count
                    estimated_remaining_seconds = _estimate_remaining_seconds(
                        "validating",
                        epoch,
                        batch_index,
                        config["epochs"],
                        train_batches,
                        val_batches,
                        train_batch_average,
                        val_batch_average,
                    )
                    if progress_callback:
                        progress_callback({
                            "stage": "validating",
                            "epoch": epoch,
                            "batch": batch_index,
                            "batches": val_batches,
                            "train_batches": train_batches,
                            "val_batches": val_batches,
                            "train_loss": train_loss_total / train_seen,
                            "train_accuracy": train_correct / train_seen,
                            "val_loss": val_loss_total / val_seen,
                            "val_accuracy": val_correct / val_seen,
                            "device": device.type,
                            "elapsed_seconds": time.perf_counter() - started_at,
                            "epoch_seconds": time.perf_counter() - epoch_started_at,
                            "train_samples": train_samples,
                            "val_samples": val_samples,
                            "samples_processed": samples_processed,
                            "total_samples": total_samples,
                            "sample_elapsed_seconds": time.perf_counter() - sample_started_at,
                            "batch_seconds": batch_seconds,
                            "estimated_remaining_seconds": estimated_remaining_seconds,
                            "effective_batch_size": effective_batch_size,
                            "warning": training_warning,
                        })
                    val_batch_started_at = time.perf_counter()

            metrics = {
                "epoch": epoch,
                "train_loss": train_loss_total / train_seen,
                "val_loss": val_loss_total / val_seen,
                "train_accuracy": train_correct / train_seen,
                "val_accuracy": val_correct / val_seen,
            }
            for key in history:
                history[key].append(metrics[key])
            if scheduler is not None:
                scheduler.step(metrics["val_loss"])
            if metrics["val_loss"] < best_val_loss:
                best_val_loss = metrics["val_loss"]
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if metrics["val_accuracy"] > best_val_accuracy:
                best_val_accuracy = metrics["val_accuracy"]
                best_evaluation = _metrics(
                    expected, predicted, class_names, metrics["val_loss"]
                )
                best_checkpoint = {
                    "format_version": 1,
                    "model_key": model_key,
                    "state_dict": {
                        key: value.detach().cpu().clone()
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
                }
                _save_checkpoint(training_path, best_checkpoint)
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
                    "device": device.type,
                    "cpu_threads": cpu_threads,
                    "epoch_seconds": time.perf_counter() - epoch_started_at,
                    "train_samples": train_samples,
                    "val_samples": val_samples,
                    "samples_processed": samples_processed,
                    "total_samples": total_samples,
                    "sample_elapsed_seconds": time.perf_counter() - sample_started_at,
                    "training_mode": config["training_mode"],
                    "estimated_remaining_seconds": _estimate_remaining_seconds(
                        "training",
                        epoch + 1,
                        0,
                        config["epochs"],
                        train_batches,
                        val_batches,
                        train_batch_seconds_total / train_batch_count
                        if train_batch_count else 0.0,
                        val_batch_seconds_total / val_batch_count
                        if val_batch_count else 0.0,
                    ),
                    "epochs_completed": epochs_completed,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                })
            if (
                epochs_without_improvement >= config.get("early_stopping_patience", 3)
                and (
                    model_key in RECURRENT_MODEL_KEYS
                    or (
                        model_key == "convnext_tiny"
                        and config["early_stopping"]
                    )
                )
            ):
                stopped_early = True
                break

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_seconds = time.perf_counter() - started_at
        if best_checkpoint is None:
            raise RuntimeError("Training completed without producing a best checkpoint.")
        best_checkpoint.update({
            "history": {key: values[:] for key, values in history.items()},
            "best_val_accuracy": best_val_accuracy,
            "elapsed_seconds": elapsed_seconds,
            "evaluation": best_evaluation,
            "config": config,
            "device": device.type,
            "cpu_threads": cpu_threads,
            "train_samples": train_samples,
            "val_samples": val_samples,
            "samples_processed": samples_processed,
            "total_samples": total_samples,
            "epochs_completed": epochs_completed,
            "stopped_early": stopped_early,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "sample_elapsed_seconds": (
                time.perf_counter() - sample_started_at
                if sample_started_at is not None else 0.0
            ),
            "effective_batch_size": effective_batch_size,
            "warning": training_warning,
            "estimated_remaining_seconds": 0.0,
        })
        _save_checkpoint(training_path, best_checkpoint)
        if progress_callback:
            progress_callback({
                "stage": "saving_checkpoint",
                "epoch": config["epochs"],
                "epochs_completed": epochs_completed,
                "stopped_early": stopped_early,
                "elapsed_seconds": elapsed_seconds,
                "device": device.type,
                "cpu_threads": cpu_threads,
                "training_mode": config["training_mode"],
                "effective_batch_size": effective_batch_size,
                "warning": training_warning,
                "estimated_remaining_seconds": 0.0,
            })
        training_path.replace(path)
        training_path.with_suffix(".json").replace(path.with_suffix(".json"))
        return {
            "history": history,
            "best_val_accuracy": best_val_accuracy,
            "elapsed_seconds": elapsed_seconds,
            "invalid_images": invalid_images,
            "config": config,
            "evaluation": best_evaluation,
            "model_path": str(path),
            "device": device.type,
            "cpu_threads": cpu_threads,
            "train_samples": train_samples,
            "val_samples": val_samples,
            "samples_processed": samples_processed,
            "total_samples": total_samples,
            "epochs_completed": epochs_completed,
            "stopped_early": stopped_early,
            "sample_elapsed_seconds": (
                time.perf_counter() - sample_started_at
                if sample_started_at is not None else 0.0
            ),
            "effective_batch_size": effective_batch_size,
            "warning": training_warning,
            "estimated_remaining_seconds": 0.0,
        }
    finally:
        for temporary_path in (training_path, training_path.with_suffix(".json")):
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass


def load_checkpoint(model_key, path=None):
    path = path or checkpoint_path(model_key)
    if not path.is_file():
        raise FileNotFoundError(f"No trained {MODEL_SPECS[model_key]['title']} checkpoint exists.")
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, pickle.UnpicklingError) as error:
        raise RuntimeError(
            f"Unable to read the {MODEL_SPECS[model_key]['title']} checkpoint: {error}"
        ) from error
    if not isinstance(checkpoint, dict):
        raise RuntimeError("The model checkpoint must contain a dictionary.")
    required = ("model_key", "state_dict", "class_names", "class_to_idx", "config")
    if any(key not in checkpoint for key in required):
        raise RuntimeError("The model checkpoint is missing required model metadata.")
    if checkpoint["model_key"] != model_key:
        raise RuntimeError("The checkpoint architecture does not match the requested model.")
    class_names = checkpoint["class_names"]
    if not isinstance(class_names, list) or not class_names:
        raise RuntimeError("The model checkpoint has invalid class names.")
    expected_mapping = {name: index for index, name in enumerate(class_names)}
    if checkpoint["class_to_idx"] != expected_mapping:
        raise RuntimeError("The checkpoint class mapping is inconsistent.")
    return checkpoint


def read_checkpoint_metadata(model_key):
    """Read checkpoint metadata without loading the model parameters into RAM."""
    path = checkpoint_path(model_key).with_suffix(".json")
    if not path.is_file():
        return load_checkpoint(model_key)
    try:
        with path.open(encoding="utf-8") as source:
            metadata = json.load(source)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Unable to read model metadata: {error}") from error
    if not isinstance(metadata, dict) or metadata.get("model_key") != model_key:
        raise RuntimeError("The model metadata does not match the requested architecture.")
    if not isinstance(metadata.get("class_names"), list) or not metadata["class_names"]:
        raise RuntimeError("The model metadata has invalid class names.")
    expected_mapping = {
        name: index for index, name in enumerate(metadata["class_names"])
    }
    if metadata.get("class_to_idx") != expected_mapping:
        raise RuntimeError("The model metadata class mapping is inconsistent.")
    return metadata


def load_advanced_model(model_key):
    checkpoint = load_checkpoint(model_key)
    try:
        model_options = (
            {
                "hidden_size": checkpoint["config"]["hidden_size"],
                "num_layers": checkpoint["config"]["num_layers"],
                "image_size": checkpoint["config"]["image_size"],
                "sequence_length": checkpoint["config"]["sequence_length"],
                "feature_dim": checkpoint["config"]["feature_dim"],
                "dropout": checkpoint["config"].get("dropout", 0.25),
            }
            if model_key in RECURRENT_MODEL_KEYS
            else {}
        )
        model = build_model(
            model_key,
            len(checkpoint["class_names"]),
            pretrained=False,
            **model_options,
        )
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    except (KeyError, RuntimeError, TypeError, ValueError) as error:
        raise RuntimeError(
            f"Unable to load the {MODEL_SPECS[model_key]['title']} model weights: {error}"
        ) from error
    model.eval()
    return model, checkpoint


def _validation_loader(checkpoint, model_key):
    config = validate_config(checkpoint["config"])
    _, _, loader, invalid_images = _dataset_loaders(
        config,
        include_training=False,
        expected_class_names=checkpoint["class_names"],
        model_key=model_key,
    )
    return loader, invalid_images


def evaluate_advanced_model(model_key):
    model, checkpoint = load_advanced_model(model_key)
    loader, invalid_images = _validation_loader(checkpoint, model_key)
    loss_function = nn.CrossEntropyLoss()
    expected, predicted = [], []
    loss_total = 0.0
    seen = 0
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            loss_total += loss_function(logits, labels).item() * labels.size(0)
            expected.extend(labels.tolist())
            predicted.extend(logits.argmax(dim=1).tolist())
            seen += labels.size(0)
    if not seen:
        raise RuntimeError("The validation split has no readable images.")
    result = _metrics(
        expected,
        predicted,
        checkpoint["class_names"],
        loss_total / seen,
    )
    result["config"] = checkpoint["config"]
    result["invalid_images"] = invalid_images
    result["training_time"] = checkpoint.get("elapsed_seconds")
    checkpoint["evaluation"] = result
    _save_checkpoint(checkpoint_path(model_key), checkpoint)
    return result


def predict_advanced_image(model_key, image):
    model, checkpoint = load_advanced_model(model_key)
    config = validate_config(checkpoint["config"])
    if model_key in RECURRENT_MODEL_KEYS:
        tensor = preprocess_recurrent_image(
            image,
            config["image_size"],
            config["sequence_length"],
            config["feature_dim"],
        )
    else:
        pipeline = transforms.Compose([
            transforms.Resize((config["image_size"], config["image_size"])),
            transforms.ToTensor(),
            transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
        ])
        tensor = pipeline(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1).squeeze(0).tolist()
    class_names = checkpoint["class_names"]
    best_index = max(range(len(probabilities)), key=probabilities.__getitem__)
    return {
        "model": model_key,
        "predicted_class": class_names[best_index],
        "confidence": probabilities[best_index],
        "probabilities": [
            {"class_name": name, "probability": probability}
            for name, probability in zip(class_names, probabilities)
        ],
    }


def model_comparison():
    comparison = {}
    for model_key, spec in MODEL_SPECS.items():
        path = checkpoint_path(model_key)
        if not path.is_file():
            comparison[model_key] = {
                "title": spec["title"],
                "available": False,
            }
            continue
        try:
            checkpoint = read_checkpoint_metadata(model_key)
            evaluation = checkpoint.get("evaluation")
            if not isinstance(evaluation, dict):
                comparison[model_key] = {
                    "title": spec["title"],
                    "available": False,
                    "error": "Evaluation metrics are not available for this checkpoint.",
                }
                continue
            comparison[model_key] = {
                "title": spec["title"],
                "available": True,
                "accuracy": evaluation.get("accuracy"),
                "precision": evaluation.get("precision"),
                "recall": evaluation.get("recall"),
                "f1_score": evaluation.get("f1_score"),
                "training_time": checkpoint.get("elapsed_seconds"),
            }
        except (RuntimeError, FileNotFoundError) as error:
            comparison[model_key] = {
                "title": spec["title"],
                "available": False,
                "error": str(error),
            }
    return comparison
