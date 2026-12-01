"""Encode earlier notes or labelled chords as GRU inputs."""

from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from tonnetz_gnn.config import BaselineConfig
from tonnetz_gnn.data.tonnetz import PITCH_CLASSES

# Chord-input layout per step, as written by _chord_features plus duration.
TONES = slice(0, PITCH_CLASSES)
ROOTS = slice(PITCH_CLASSES, 2 * PITCH_CLASSES)
CHORD_TYPE_AND_DURATION = slice(2 * PITCH_CLASSES, None)
# Changing any of these settings changes the prepared examples.
PREPARATION_FIELDS = {
    "dataset_path", "context_length", "input_representation",
    "train_pieces", "validation_pieces", "test_pieces",
}


@dataclass(frozen=True)
class TensorSplit:
    inputs: torch.Tensor
    lengths: torch.Tensor
    targets: torch.Tensor
    locations: list[dict]
    previous_chords: torch.Tensor | None = None


def load_dataset(path: Path, config: BaselineConfig) -> tuple[dict, str]:
    source = path.read_bytes()
    dataset = json.loads(source)
    recorded_config = BaselineConfig.model_validate(dataset["config"])
    recorded = recorded_config.model_dump(include=PREPARATION_FIELDS)
    expected = config.model_dump(include=PREPARATION_FIELDS)
    differing = sorted(field for field in PREPARATION_FIELDS if recorded[field] != expected[field])
    if differing:
        names = ", ".join(field.replace("_", " ") for field in differing)
        raise ValueError(f"Dataset preparation settings differ from the configuration: {names}")
    if set(dataset["splits"]) != set(config.splits):
        raise ValueError("Dataset must contain training, validation and test splits")
    return dataset, hashlib.sha256(source).hexdigest()


def input_size(config: BaselineConfig) -> int:
    note_features = PITCH_CLASSES + 1
    if config.input_representation == "chords":
        return note_features + PITCH_CLASSES + len(config.chord_types)
    return note_features


def chord_classes(config: BaselineConfig) -> list[dict]:
    return [
        {"root": root, "chord_type": chord_type}
        for root in range(PITCH_CLASSES) for chord_type in config.chord_types
    ]


def _chord_features(chord: dict, config: BaselineConfig) -> list[int]:
    root = chord["root"]
    pitches = chord["pitch_classes"]
    if type(root) is not int or not 0 <= root < PITCH_CLASSES:
        raise ValueError("Chord root must be an absolute pitch class")
    if not pitches or any(
        type(pitch) is not int or not 0 <= pitch < PITCH_CLASSES for pitch in pitches
    ):
        raise ValueError("Chord tones must be nonempty absolute pitch classes")
    if chord["chord_type"] not in config.chord_types:
        raise ValueError(f"Unsupported context chord type: {chord['chord_type']}")
    activity = [int(pitch in pitches) for pitch in range(PITCH_CLASSES)]
    root_marker = [int(pitch == root) for pitch in range(PITCH_CLASSES)]
    quality = [int(kind == chord["chord_type"]) for kind in config.chord_types]
    return [*activity, *root_marker, *quality]


def _context_tensor(example: dict, config: BaselineConfig) -> torch.Tensor:
    context = example["context"]
    if not context or len(context) > config.context_length:
        raise ValueError("Prediction context must contain between 1 and context_length input steps")
    cutoff = Fraction(example["query_time"])
    features = []
    previous_onset = Fraction(-1)
    for state in context:
        onset = Fraction(state["onset"])
        duration = Fraction(state["duration"])
        if onset < 0 or onset >= cutoff or duration < 0 or onset + duration > cutoff:
            raise ValueError("Prediction context contains target-onset or future notes or chords")
        if onset < previous_onset:
            raise ValueError("Prediction context must follow score time")
        previous_onset = onset
        if config.input_representation == "chords":
            activity = _chord_features(state, config)
        else:
            activity = state["node_features"]
            if len(activity) != PITCH_CLASSES or any(value not in (0, 1) for value in activity):
                raise ValueError("Each state must contain twelve binary node features")
        features.append([*activity, float(duration)])
    return torch.tensor(features, dtype=torch.float32)


def encode_split(dataset: dict, name: str, config: BaselineConfig) -> TensorSplit:
    pieces = dataset["splits"][name]
    if [piece["piece"] for piece in pieces] != config.splits[name]:
        raise ValueError(f"Unexpected piece list in {name} split")
    classes = chord_classes(config)
    label_indices = {
        (label["root"], label["chord_type"]): index
        for index, label in enumerate(classes)
    }
    contexts = []
    targets = []
    locations = []
    previous_chords = []
    for piece in pieces:
        for example in piece["examples"]:
            contexts.append(_context_tensor(example, config))
            target_index = example["target_harmony_index"]
            if not 0 <= target_index < len(piece["harmonies"]):
                raise ValueError("Target harmony index is outside the reference list")
            target = piece["harmonies"][target_index]
            if Fraction(target["onset"]) != Fraction(example["query_time"]):
                raise ValueError("Target chord onset differs from the prediction time")
            label = (target["root"], target["chord_type"])
            if label not in label_indices:
                raise ValueError(f"Unsupported reference chord {label} in {piece['piece']}")
            targets.append(label_indices[label])
            locations.append({"piece": piece["piece"], "query_time": example["query_time"]})
            if config.input_representation == "chords":
                previous = example["context"][-1]
                previous_chords.append(label_indices[(previous["root"], previous["chord_type"])])
    if not contexts:
        raise ValueError(f"No prediction examples in {name} split")
    return TensorSplit(
        pad_sequence(contexts, batch_first=True),
        torch.tensor([len(context) for context in contexts], dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
        locations,
        torch.tensor(previous_chords, dtype=torch.long) if previous_chords else None,
    )


def transpose_inputs(inputs: torch.Tensor, semitones: int) -> torch.Tensor:
    """Shift chord tones and root flags up; types and durations stay."""
    shifted = inputs.clone()
    shifted[..., TONES] = inputs[..., TONES].roll(semitones, dims=-1)
    shifted[..., ROOTS] = inputs[..., ROOTS].roll(semitones, dims=-1)
    return shifted


def transpose_classes(classes: torch.Tensor, semitones: int, type_count: int) -> torch.Tensor:
    """Shift the roots of root-major chord class indices, keeping their types."""
    roots = (classes // type_count + semitones) % PITCH_CLASSES
    return roots * type_count + classes % type_count


def augment_transpositions(split: TensorSplit, config: BaselineConfig) -> TensorSplit:
    """Make twelve training copies, shifting input tones, roots and target roots together."""
    if split.previous_chords is None:
        raise ValueError("Training transposition requires chord inputs")
    type_count = len(config.chord_types)
    shifts = range(PITCH_CLASSES)
    locations = [
        {**location, "transposition_semitones": semitones}
        for semitones in shifts for location in split.locations
    ]
    return TensorSplit(
        torch.cat([transpose_inputs(split.inputs, semitones) for semitones in shifts]),
        split.lengths.repeat(PITCH_CLASSES),
        torch.cat([transpose_classes(split.targets, semitones, type_count) for semitones in shifts]),
        locations,
        torch.cat([
            transpose_classes(split.previous_chords, semitones, type_count) for semitones in shifts
        ]),
    )
