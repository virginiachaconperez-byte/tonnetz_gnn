"""Evaluate a saved baseline without changing its weights."""

from pathlib import Path

import torch

from tonnetz_gnn.config import BaselineConfig
from tonnetz_gnn.evaluation.metrics import prediction_metrics
from tonnetz_gnn.models import build_model
from tonnetz_gnn.models.gru import ChordPredictor
from tonnetz_gnn.training.data import (
    TensorSplit, chord_classes, encode_split, input_size, load_dataset,
)


def restore_model(checkpoint: dict) -> tuple[ChordPredictor, BaselineConfig, list[dict]]:
    config = BaselineConfig.model_validate(checkpoint["config"])
    classes = chord_classes(config)
    if classes != checkpoint["classes"]:
        raise ValueError("Checkpoint chord classes differ from its configuration")
    model = build_model(config, len(classes), input_size(config))
    # Buffers such as the Tonnetz connections are fixed by the configuration.
    for name, expected in model.named_buffers():
        if not torch.equal(expected, checkpoint["state_dict"][name]):
            raise ValueError("Checkpoint connections differ from its configured architecture")
    model.load_state_dict(checkpoint["state_dict"])
    return model, config, classes


def load_run(
    checkpoint_path: Path, dataset_path: Path, split_name: str,
) -> tuple[dict, ChordPredictor, BaselineConfig, list[dict], str, TensorSplit]:
    """Restore a checkpoint and encode one split of the dataset it was trained on."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model, config, classes = restore_model(checkpoint)
    dataset, dataset_hash = load_dataset(dataset_path, config)
    if dataset_hash != checkpoint["dataset_sha256"]:
        raise ValueError("Dataset differs from the one used during training")
    return checkpoint, model, config, classes, dataset_hash, encode_split(dataset, split_name, config)


def evaluate_checkpoint(
    checkpoint_path: Path, dataset_path: Path, split_name: str = "test",
) -> dict:
    if split_name not in ("validation", "test"):
        raise ValueError("Evaluation split must be validation or test")
    checkpoint, model, config, classes, dataset_hash, evaluation = load_run(
        checkpoint_path, dataset_path, split_name,
    )
    model_logits = model.predict_logits(evaluation.inputs, evaluation.lengths)
    predictions = model_logits.argmax(dim=1).tolist()

    counts = torch.tensor(checkpoint["class_counts"], dtype=torch.float32)
    frequency_logits = (counts + 1).log().expand(len(evaluation.targets), -1)

    report = {
        "model": config.architecture,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "input_representation": config.input_representation,
        "transpose_training": config.transpose_training,
        "dataset_sha256": dataset_hash,
        "best_epoch": checkpoint["best_epoch"],
        "torch_version": str(torch.__version__),
        "evaluation_split": split_name,
        f"{split_name}_pieces": config.splits[split_name],
        f"{split_name}_examples": len(evaluation.targets),
        "unseen_training_targets": (counts[evaluation.targets] == 0).sum().item(),
        "gru": prediction_metrics(model_logits, evaluation.targets),
        "training_frequency_baseline": prediction_metrics(frequency_logits, evaluation.targets),
        "frequency_smoothing": 1,
        "predictions": [
            {
                **location,
                "target": classes[target],
                "prediction": classes[prediction],
            }
            for location, target, prediction in zip(
                evaluation.locations, evaluation.targets.tolist(), predictions, strict=True,
            )
        ],
    }
    if evaluation.previous_chords is not None:
        transitions = torch.tensor(checkpoint["transition_counts"], dtype=torch.float32)
        rows = transitions[evaluation.previous_chords]
        unseen = rows.sum(dim=1) == 0
        rows[unseen] = counts
        transition_logits = (rows + 1).log()
        report["chord_transition_baseline"] = prediction_metrics(transition_logits, evaluation.targets)
        report["transition_smoothing"] = 1
        report["unseen_previous_chords"] = unseen.sum().item()
        # A pitch-content change can keep the root and type, so copying the
        # previous chord already scores; these metrics leave such targets out.
        changed = evaluation.targets != evaluation.previous_chords
        report["label_changes"] = {
            "examples": changed.sum().item(),
            "gru": prediction_metrics(model_logits[changed], evaluation.targets[changed]),
            "chord_transition_baseline": prediction_metrics(
                transition_logits[changed], evaluation.targets[changed],
            ),
        }
    return report
