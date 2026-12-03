"""Detect chord changes from notes: pitch-class distance against the tonal centroid.

Fixed before the first run. Every point where the sounding notes change is a
candidate; it is a true change if an annotated chord with a different root or
type starts there. Each candidate is scored by how far the notes of the
window before it are from those of the window after it, either as plain
pitch-class profiles or as tonal centroids (Harte, Sandler and Gasser 2006).
Windows of 1 and 2 quarter notes are both reported. Average precision needs no
threshold; its chance level is the share of candidates that are true changes.
"""

import argparse
from bisect import bisect_left, bisect_right
from fractions import Fraction
import math
from pathlib import Path

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import load_fold_plan
from tonnetz_gnn.data.harmonies import load_harmonies
from tonnetz_gnn.data.notes import load_notes
from tonnetz_gnn.data.preparation import table_path
from tonnetz_gnn.data.states import build_states
from tonnetz_gnn.data.tonnetz import PITCH_CLASSES, tonal_centroid

WINDOWS = (Fraction(1), Fraction(2))


def _profile(states: list, onsets: list, start: Fraction, end: Fraction) -> list[float]:
    """Duration each pitch class sounds within [start, end), as shares of the total.

    Only the states that can overlap the window are read, in the same order as
    a full scan, so the float sums are unchanged.
    """
    weights = [0.0] * PITCH_CLASSES
    for state in states[max(bisect_right(onsets, start) - 1, 0) : bisect_left(onsets, end)]:
        overlap = min(state.onset + state.duration, end) - max(state.onset, start)
        if overlap > 0:
            for pitch, active in enumerate(state.node_features):
                weights[pitch] += float(overlap) * active
    total = sum(weights)
    return [weight / total for weight in weights] if total else weights


def _distance(first: list[float], second: list[float]) -> float:
    return math.dist(first, second)


def chord_changes(harmonies: list) -> list[Fraction]:
    """Onsets of chords with a different root or type from the one before."""
    return [
        later.onset
        for earlier, later in zip(harmonies, harmonies[1:])
        if (earlier.root, earlier.chord_type) != (later.root, later.chord_type)
    ]


def _candidates(
    corpus: Path, piece: str, window: Fraction
) -> list[tuple[Fraction, float, float, bool]]:
    """(onset, pitch-class jump, centroid jump, is a chord change) at each new note state."""
    states = [
        state
        for state in build_states(load_notes(table_path(corpus, "notes", piece)))
        if state.duration > 0
    ]
    harmonies = load_harmonies(table_path(corpus, "harmonies", piece))
    changes = set(chord_changes(harmonies))
    onsets = [state.onset for state in states]
    results = []
    for state in states[1:]:
        before = _profile(states, onsets, state.onset - window, state.onset)
        after = _profile(states, onsets, state.onset, state.onset + window)
        results.append(
            (
                state.onset,
                _distance(before, after),
                _distance(tonal_centroid(before), tonal_centroid(after)),
                state.onset in changes,
            )
        )
    return results


def _average_precision(scores: list[float], positives: list[bool]) -> float:
    ranked = sorted(zip(scores, positives, strict=True), key=lambda pair: -pair[0])
    hits, total = 0, 0.0
    for rank, (_, positive) in enumerate(ranked, start=1):
        if positive:
            hits += 1
            total += hits / rank
    return total / max(hits, 1)


def _evaluate(corpus: Path, pieces: list[str]) -> dict:
    report = {}
    for window in WINDOWS:
        candidates = [item for piece in pieces for item in _candidates(corpus, piece, window)]
        positives = [item[3] for item in candidates]
        report[f"{window} quarter notes"] = {
            "candidates": len(candidates),
            "chance": sum(positives) / len(positives),
            "pitch_class_profile": _average_precision([item[1] for item in candidates], positives),
            "tonal_centroid": _average_precision([item[2] for item in candidates], positives),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, default=Path("configs/folds-all-movements.toml"))
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/dcml-mozart"))
    parser.add_argument("--shift-folds", type=Path, default=Path("configs/folds-romantic.toml"))
    parser.add_argument("--output", type=Path, required=True, help="New JSON file.")
    args = parser.parse_args()
    try:
        mozart = [piece for fold in load_fold_plan(args.folds).folds for piece in fold]
        romantic_plan = load_fold_plan(args.shift_folds)
        romantic = [piece for fold in romantic_plan.folds for piece in fold]
        report = {
            "mozart": _evaluate(args.corpus, mozart),
            "romantic": _evaluate(Path(romantic_plan.dataset_path), romantic),
        }
        save_json(report, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    for corpus, windows in report.items():
        for window, values in windows.items():
            scores = (
                f"chance {values['chance']:.3f}  pitch-class {values['pitch_class_profile']:.3f}  "
                f"tonal centroid {values['tonal_centroid']:.3f}"
            )
            print(f"{corpus:9} {window:16} {scores}  ({values['candidates']} candidates)")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
