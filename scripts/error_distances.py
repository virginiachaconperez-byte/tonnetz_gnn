"""Measure how far wrong next-chord predictions are from their targets.

Sevenths are reduced to their triad (Mm7 and MM7 to major, mm7 and mM7 to
minor). A wrong prediction can then keep the target's triad and differ only
in its seventh, lie some P, L and R moves away on the dual Tonnetz, or involve
a chord with no major or minor triad. Root distance on the circle of fifths
is a second yardstick that ignores chord quality.
"""

import argparse
from collections import Counter
import json
from pathlib import Path

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.data.tonnetz import PITCH_CLASSES, dual_distances

TRIAD_OF = {"M": "M", "Mm7": "M", "MM7": "M", "m": "m", "mm7": "m", "mM7": "m"}
FIFTH = 7
DISTANCES = dual_distances()


def _fifths_apart(first: int, second: int) -> int:
    steps = (second - first) * FIFTH % PITCH_CLASSES
    return min(steps, PITCH_CLASSES - steps)


def _uniform_reference() -> dict[str, float]:
    """Dual distances from a triad to the other 23, as if a wrong triad were random."""
    counts = Counter(distance for distance in DISTANCES[(0, "M")].values() if distance)
    total = sum(counts.values())
    return {f"distance_{distance}": count / total for distance, count in sorted(counts.items())}


def _model_errors(predictions: list[dict]) -> dict:
    wrong = [entry for entry in predictions if entry["target"] != entry["prediction"]]
    kinds = Counter()
    fifths = []
    for entry in wrong:
        target, guess = entry["target"], entry["prediction"]
        fifths.append(_fifths_apart(target["root"], guess["root"]))
        triads = [TRIAD_OF.get(chord["chord_type"]) for chord in (target, guess)]
        if None in triads:
            kinds["no_triad"] += 1
            continue
        distance = DISTANCES[(target["root"], triads[0])][(guess["root"], triads[1])]
        kinds["same_triad" if distance == 0 else f"distance_{distance}"] += 1
    triad_errors = sum(count for kind, count in kinds.items() if kind.startswith("distance_"))
    return {
        "predictions": len(predictions),
        "wrong": len(wrong),
        "share_of_wrong": {kind: count / len(wrong) for kind, count in sorted(kinds.items())},
        "among_different_triads": {
            kind: count / triad_errors
            for kind, count in sorted(kinds.items())
            if kind.startswith("distance_")
        },
        "mean_fifths_apart": sum(fifths) / len(fifths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, required=True, help="Folder searched for validation.json files."
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSON file.")
    args = parser.parse_args()
    try:
        by_model = {}
        for path in sorted(args.runs.rglob("validation.json")):
            report = json.loads(path.read_text(encoding="utf-8"))
            by_model.setdefault(path.parent.parent.name, []).extend(report["predictions"])
        if not by_model:
            raise ValueError(f"No validation.json files under {args.runs}")
        summary = {
            "runs": str(args.runs),
            "uniform_wrong_triad": _uniform_reference(),
            "models": {name: _model_errors(predictions) for name, predictions in by_model.items()},
        }
        save_json(summary, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    reference = summary["uniform_wrong_triad"]["distance_1"]
    print(f"Uniform wrong triad: one PLR move away {100 * reference:.1f}%")
    for name, errors in summary["models"].items():
        shares = errors["share_of_wrong"]
        near = errors["among_different_triads"].get("distance_1", 0)
        print(
            f"{name:18} wrong {errors['wrong']:6}: same triad {100 * shares.get('same_triad', 0):5.1f}%, "
            f"no triad {100 * shares.get('no_triad', 0):5.1f}%, one PLR move among other triads "
            f"{100 * near:5.1f}%, roots {errors['mean_fifths_apart']:.2f} fifths apart"
        )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
