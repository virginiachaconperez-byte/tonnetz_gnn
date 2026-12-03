"""Export pieces, predictions and explanations for the local 3D Tonnetz explorer.

For each chosen piece, the models come from the fold where that piece was
held out, so every prediction shown is a validation prediction. The chord
labels of every non-test movement are exported for training in the browser.
The output is derived from a CC BY-NC-SA corpus and stays local.
"""

import argparse
from fractions import Fraction
import json
from pathlib import Path

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.data.harmonies import load_harmonies
from tonnetz_gnn.data.preparation import table_path
from tonnetz_gnn.evaluation.baseline import load_run
from tonnetz_gnn.evaluation.explanations import integrated_gradients

MODELS = ("chord-transposed", "tonnetz-gru", "node-gru")
SEED = 1
TOP = 3


def _chord(harmony) -> dict:
    return {
        "onset": float(harmony.onset),
        "duration": float(harmony.duration),
        "root": harmony.root,
        "type": harmony.chord_type,
        "pitches": list(harmony.pitch_classes),
        "label": harmony.source_label,
    }


def _held_out_fold(runs: Path, piece: str) -> Path:
    for fold in sorted(runs.glob("fold-*")):
        config = json.loads((fold / "dataset.json").read_text(encoding="utf-8"))["config"]
        if piece in config["validation_pieces"]:
            return fold
    raise ValueError(f"{piece} is not a validation piece under {runs}")


def _predictions(fold: Path, piece: str) -> list[dict]:
    examples = None
    for name in MODELS:
        _, model, _, classes, _, split = load_run(
            fold / name / f"seed-{SEED}" / "checkpoint.pt", fold / "dataset.json", "validation"
        )
        rows = [
            index for index, location in enumerate(split.locations) if location["piece"] == piece
        ]
        inputs, lengths, targets = split.inputs[rows], split.lengths[rows], split.targets[rows]
        probabilities = model.predict_logits(inputs, lengths).softmax(dim=1)
        attributions, _ = integrated_gradients(model, inputs, lengths, probabilities.argmax(dim=1))
        if examples is None:
            examples = [
                {
                    "time": float(Fraction(split.locations[row]["query_time"])),
                    "target": classes[targets[position]],
                    "models": {},
                }
                for position, row in enumerate(rows)
            ]
        top = probabilities.topk(TOP, dim=1)
        for position, example in enumerate(examples):
            length = lengths[position].item()
            example["models"][name] = _model_view(
                classes,
                top.values[position],
                top.indices[position],
                attributions[position][:length],
            )
    return examples


def _model_view(classes, values, indices, attributions) -> dict:
    """One model's top guesses with probabilities, and its attributions per earlier chord."""
    guesses = zip(values.tolist(), indices.tolist(), strict=True)
    return {
        "top": [{**classes[index], "probability": round(value, 4)} for value, index in guesses],
        "attributions": [[round(value, 4) for value in step] for step in attributions.tolist()],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, required=True, help="Cross-validation folder with fold-N runs."
    )
    parser.add_argument(
        "--pieces", required=True, help="Comma-separated validation pieces to show."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New JSON file inside explorer/data."
    )
    args = parser.parse_args()
    try:
        first = json.loads((args.runs / "fold-1" / "dataset.json").read_text(encoding="utf-8"))[
            "config"
        ]
        corpus = Path(first["dataset_path"])
        movements = sorted({*first["train_pieces"], *first["validation_pieces"]})
        shown = {}
        for piece in args.pieces.split(","):
            harmonies = load_harmonies(table_path(corpus, "harmonies", piece))
            shown[piece] = {
                "chords": [_chord(harmony) for harmony in harmonies],
                "predictions": _predictions(_held_out_fold(args.runs, piece), piece),
            }
        training = {
            piece: [
                [harmony.root, harmony.chord_type]
                for harmony in load_harmonies(table_path(corpus, "harmonies", piece))
            ]
            for piece in movements
        }
        save_json(
            {"chord_types": first["chord_types"], "pieces": shown, "training": training},
            args.output,
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))
    counts = f"{len(shown)} pieces with predictions and {len(training)} training movements"
    print(f"Exported {counts} to {args.output}")


if __name__ == "__main__":
    main()
