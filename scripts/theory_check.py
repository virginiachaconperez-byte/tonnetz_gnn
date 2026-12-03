"""Compare explanations of dominant-seventh resolutions with music theory.

Selected examples end on a dominant seventh chord whose root falls a fifth to
the correctly predicted major or minor triad, as in G7 to C. Tonal theory
names the third of the dominant (the leading tone, B) and its seventh (F) as
the tones that drive this resolution. The script measures what share of the
positive attribution on the last chord's four tones goes to those two; an
explanation that ignored them in favour of root and fifth would be below 50%.
It also reports the share of all positive attribution that the last chord
receives.
"""

import argparse
import json
from pathlib import Path

import torch

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.data.tonnetz import PITCH_CLASSES
from tonnetz_gnn.evaluation.baseline import load_run
from tonnetz_gnn.evaluation.explanations import integrated_gradients
from tonnetz_gnn.training.data import CHORD_TYPE_AND_DURATION, ROOTS

FALL_TO_TONIC = 5
LEADING_TONE, SEVENTH, FIFTH = 4, 10, 7


def _resolutions(split, config, predictions: torch.Tensor) -> torch.Tensor:
    """Indices of correctly predicted V7 to I (or i) resolutions."""
    type_count = len(config.chord_types)
    last = split.inputs[torch.arange(len(split.lengths)), split.lengths - 1]
    last_root = last[:, ROOTS].argmax(dim=1)
    last_type = last[:, CHORD_TYPE_AND_DURATION][:, :type_count].argmax(dim=1)
    target_root, target_type = split.targets // type_count, split.targets % type_count
    triads = torch.tensor([config.chord_types.index(kind) for kind in ("M", "m")])
    selected = (
        (last_type == config.chord_types.index("Mm7"))
        & (target_root == (last_root + FALL_TO_TONIC) % PITCH_CLASSES)
        & torch.isin(target_type, triads)
        & (predictions == split.targets)
    )
    return selected.nonzero().flatten(), last_root


def _check(checkpoint: Path, dataset: Path) -> dict:
    _, model, config, _, _, split = load_run(checkpoint, dataset, "validation")
    predictions = model.predict_logits(split.inputs, split.lengths).argmax(dim=1)
    indices, last_root = _resolutions(split, config, predictions)
    if not len(indices):
        raise ValueError(f"{checkpoint}: no correctly predicted dominant-seventh resolution")
    attributions, _ = integrated_gradients(
        model,
        split.inputs[indices],
        split.lengths[indices],
        split.targets[indices],
    )
    tendency, last_chord = [], []
    for row, index in enumerate(indices.tolist()):
        positive = attributions[row].clamp(min=0)
        tones = positive[split.lengths[index] - 1]
        root = last_root[index].item()
        steps = {
            name: (root + step) % PITCH_CLASSES
            for name, step in (
                ("root", 0),
                ("leading tone", LEADING_TONE),
                ("fifth", FIFTH),
                ("seventh", SEVENTH),
            )
        }
        chord_total = sum(tones[pitch] for pitch in steps.values())
        if chord_total > 0:
            tendency.append(
                ((tones[steps["leading tone"]] + tones[steps["seventh"]]) / chord_total).item()
            )
        if positive.sum() > 0:
            last_chord.append((tones.sum() / positive.sum()).item())
    return {
        "examples": len(indices),
        "tendency_share": sum(tendency) / len(tendency),
        "last_chord_share": sum(last_chord) / len(last_chord),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, required=True, help="Folder with fold-N/<model>/seed-N runs."
    )
    parser.add_argument("--models", required=True, help="Comma-separated model folder names.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file.")
    args = parser.parse_args()
    try:
        results = {}
        for name in args.models.split(","):
            runs = sorted(args.runs.glob(f"fold-*/{name}/seed-*"))
            if not runs:
                raise ValueError(f"No runs for {name} under {args.runs}")
            checks = [
                _check(run / "checkpoint.pt", run.parent.parent / "dataset.json") for run in runs
            ]
            total = sum(check["examples"] for check in checks)
            results[name] = {
                "runs": len(checks),
                "examples": total,
                **{
                    key: sum(check[key] * check["examples"] for check in checks) / total
                    for key in ("tendency_share", "last_chord_share")
                },
            }
        save_json({"runs": str(args.runs), "models": results}, args.output)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(error_message(error))

    for name, result in results.items():
        print(
            f"{name:18} {result['examples']:5} resolutions: leading tone and seventh "
            f"{100 * result['tendency_share']:.1f}% of the dominant's attribution, "
            f"last chord {100 * result['last_chord_share']:.1f}% of all"
        )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
