"""Fit a CPU predictor and select its checkpoint using validation log loss."""

from collections import Counter
from copy import deepcopy
import math
from pathlib import Path
import platform

import torch
from torch.nn import functional

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.config import BaselineConfig
from tonnetz_gnn.evaluation.metrics import prediction_metrics
from tonnetz_gnn.models import build_model
from tonnetz_gnn.models.gru import GRUChordPredictor
from tonnetz_gnn.training.data import (
    PITCH_CLASSES, augment_transpositions, chord_classes, encode_split, input_size,
    load_dataset, TensorSplit,
)


def _train_epoch(
    model: GRUChordPredictor, split: TensorSplit,
    optimizer: torch.optim.Optimizer, batch_size: int,
) -> float:
    model.train()
    order = torch.randperm(len(split.targets))
    total_loss = 0.0
    for indices in order.split(batch_size):
        optimizer.zero_grad()
        logits = model(split.inputs[indices], split.lengths[indices])
        loss = functional.cross_entropy(logits, split.targets[indices])
        if not torch.isfinite(loss):
            raise ValueError("Training loss is not finite")
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(indices)
    return total_loss / len(split.targets)


def fit_baseline(config: BaselineConfig, dataset_path: Path, output: Path) -> dict:
    torch.manual_seed(config.seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset, dataset_hash = load_dataset(dataset_path, config)
    train = encode_split(dataset, "train", config)
    source_train_examples = len(train.targets)
    if config.transpose_training:
        train = augment_transpositions(train, config)
    validation = encode_split(dataset, "validation", config)
    classes = chord_classes(config)
    output.mkdir(parents=True, exist_ok=False)

    model = build_model(config, len(classes), input_size(config))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = []
    best_loss = math.inf
    best_epoch = 0
    best_weights = None
    for epoch in range(1, config.epochs + 1):
        train_loss = _train_epoch(model, train, optimizer, config.batch_size)

        scores = model.predict_logits(validation.inputs, validation.lengths)
        metrics = prediction_metrics(scores, validation.targets)
        if not math.isfinite(metrics["log_loss"]):
            raise ValueError("Validation log loss is not finite")
        history.append({"epoch": epoch, "train_loss": train_loss, "validation": metrics})
        if metrics["log_loss"] < best_loss:
            best_loss = metrics["log_loss"]
            best_epoch = epoch
            best_weights = deepcopy(model.state_dict())
        print(
            f"Epoch {epoch}/{config.epochs}: train loss {train_loss:.4f}, "
            f"validation loss {metrics['log_loss']:.4f}, accuracy {metrics['accuracy']:.3f}"
        )

    class_counts = Counter(train.targets.tolist())
    checkpoint = {
        "state_dict": best_weights,
        "config": config.model_dump(),
        "classes": classes,
        "dataset_sha256": dataset_hash,
        "best_epoch": best_epoch,
        "class_counts": [class_counts[index] for index in range(len(classes))],
        "torch_version": str(torch.__version__),
        "parameter_count": parameter_count,
    }
    if train.previous_chords is not None:
        transitions = [[0] * len(classes) for _ in classes]
        for previous, target in zip(
            train.previous_chords.tolist(), train.targets.tolist(), strict=True,
        ):
            transitions[previous][target] += 1
        checkpoint["transition_counts"] = transitions
    torch.save(checkpoint, output / "checkpoint.pt")
    summary = {
        "model": config.architecture,
        "config": config.model_dump(),
        "classes": classes,
        "dataset_sha256": dataset_hash,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "parameter_count": parameter_count,
        "train_examples": len(train.targets),
        "source_train_examples": source_train_examples,
        "training_transpositions": list(range(PITCH_CLASSES)) if config.transpose_training else [0],
        "optimizer_steps": config.epochs * math.ceil(len(train.targets) / config.batch_size),
        "validation_examples": len(validation.targets),
        "best_epoch": best_epoch,
        "history": history,
    }
    save_json(summary, output / "training.json")
    return summary
