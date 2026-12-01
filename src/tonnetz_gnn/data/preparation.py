"""Prepare note or chord context and separate reference targets for a score."""

from pathlib import Path

from tonnetz_gnn.config import BaselineConfig
from tonnetz_gnn.data.alignment import build_chord_examples, build_examples
from tonnetz_gnn.data.harmonies import Harmony, load_harmonies
from tonnetz_gnn.data.notes import load_notes
from tonnetz_gnn.data.states import TonnetzState, build_states


def state_record(state: TonnetzState) -> dict[str, object]:
    return {
        "onset": str(state.onset),
        "duration": str(state.duration),
        "node_features": state.node_features,
    }


def harmony_record(harmony: Harmony) -> dict[str, object]:
    return {
        "onset": str(harmony.onset),
        "duration": str(harmony.duration),
        "root": harmony.root,
        "chord_type": harmony.chord_type,
        "pitch_classes": harmony.pitch_classes,
        "source_label": harmony.source_label,
    }


def prepare_piece(
    dataset_path: Path, piece: str, context_length: int,
    input_representation: str = "notes",
) -> dict:
    harmonies_file = dataset_path / "harmonies" / f"{piece}.harmonies.tsv"
    harmonies = load_harmonies(harmonies_file)
    prepared = {
        "piece": piece,
        "harmonies_file": str(harmonies_file),
        "harmonies": [harmony_record(harmony) for harmony in harmonies],
    }
    if input_representation == "chords":
        examples = build_chord_examples(harmonies, context_length)
        context_record = harmony_record
    elif input_representation == "notes":
        notes_file = dataset_path / "notes" / f"{piece}.notes.tsv"
        notes = load_notes(notes_file)
        states = build_states(notes)
        examples = build_examples(states, harmonies, context_length)
        context_record = state_record
        prepared.update({
            "notes_file": str(notes_file),
            "note_count": len(notes),
            "states": [state_record(state) for state in states],
        })
    else:
        raise ValueError(f"Unsupported input representation: {input_representation}")

    example_data = [
        {
            "query_time": str(example.query_time),
            "context": [context_record(state) for state in example.context],
            "target_harmony_index": example.target_harmony_index,
        }
        for example in examples
    ]
    return {**prepared, "examples": example_data}


def prepare_dataset(config: BaselineConfig) -> dict:
    """Prepare every configured piece, keeping each one in its configured split."""
    splits = {
        name: [
            prepare_piece(
                Path(config.dataset_path), piece, config.context_length,
                config.input_representation,
            )
            for piece in pieces
        ]
        for name, pieces in config.splits.items()
    }
    return {
        "config": config.model_dump(),
        "time_unit": "quarter_note",
        "prediction_task": "next_chord_before_reference_change",
        "splits": splits,
    }
