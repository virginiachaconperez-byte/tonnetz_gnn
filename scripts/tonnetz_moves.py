"""Count how often chord changes are single Tonnetz moves, against shuffled order.

PLR moves join a major and a minor triad that share two tones: parallel
(C-c), relative (C-a) and leading-tone exchange (C-e). Shuffling each
piece's chords keeps the chords and breaks their order, so the gap between
the observed and shuffled rates shows how much the order itself prefers
these moves. Root steps are also checked against the pitch-class Tonnetz, whose edges are
thirds and fifths. Pieces that the strict harmony reader rejects are listed.
"""

import argparse
from pathlib import Path
import random
import re
import statistics

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.data.harmonies import load_harmonies
from tonnetz_gnn.data.tonnetz import PITCH_CLASSES

SHUFFLES = 200
# Minor-triad root minus major-triad root for each move.
PLR_OFFSETS = {"P": 0, "R": 9, "L": 4}
TRIADS = ("M", "m")
# Root steps along a pitch-class Tonnetz edge: minor third, major third, fifth.
TONNETZ_STEPS = {3, 4, 5, 7, 8, 9}


def _chords(path: Path) -> list[tuple[int, str, frozenset]]:
    """Chords in order, merging repeats that keep root, type and pitch content."""
    chords = []
    for harmony in load_harmonies(path):
        chord = (harmony.root, harmony.chord_type, frozenset(harmony.pitch_classes))
        if not chords or chords[-1] != chord:
            chords.append(chord)
    return chords


def _plr_move(first: tuple, second: tuple) -> str | None:
    if {first[1], second[1]} != set(TRIADS):
        return None
    major, minor = (first, second) if first[1] == "M" else (second, first)
    offset = (minor[0] - major[0]) % PITCH_CLASSES
    return next((move for move, value in PLR_OFFSETS.items() if value == offset), None)


def _rates(pieces: list[list[tuple]]) -> dict[str, float]:
    triad_changes = plr = shared_two = changes = root_changes = root_edges = 0
    for chords in pieces:
        for first, second in zip(chords, chords[1:]):
            if first[:2] == second[:2]:
                continue
            changes += 1
            shared_two += len(first[2] & second[2]) >= 2
            step = (second[0] - first[0]) % PITCH_CLASSES
            root_changes += step != 0
            root_edges += step in TONNETZ_STEPS
            if first[1] in TRIADS and second[1] in TRIADS:
                triad_changes += 1
                plr += _plr_move(first, second) is not None
    if not triad_changes or not root_changes:
        raise ValueError("The corpus needs changes between triads and between roots")
    return {
        "plr_among_triad_changes": plr / triad_changes,
        "two_shared_tones": shared_two / changes,
        "root_step_on_tonnetz_edge": root_edges / root_changes,
    }


def _move_counts(pieces: list[list[tuple]]) -> dict[str, int]:
    counts = dict.fromkeys(PLR_OFFSETS, 0)
    for chords in pieces:
        for first, second in zip(chords, chords[1:]):
            move = _plr_move(first, second)
            if move is not None:
                counts[move] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True, help="Folder searched for harmony tables.")
    parser.add_argument("--exclude", default="^$", help="Regular expression of piece names to skip.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file.")
    args = parser.parse_args()
    try:
        excluded = re.compile(args.exclude)
        pieces, rejected = [], {}
        for path in sorted(args.corpus.rglob("*.harmonies.tsv")):
            name = path.name.removesuffix(".harmonies.tsv")
            if excluded.search(name):
                continue
            try:
                pieces.append(_chords(path))
            except ValueError as error:
                rejected[name] = str(error)
        if not pieces:
            raise ValueError(f"No usable harmony tables under {args.corpus}")
        observed = _rates(pieces)
        generator = random.Random(0)
        shuffled = [
            _rates([generator.sample(chords, len(chords)) for chords in pieces]) for _ in range(SHUFFLES)
        ]
        report = {
            "corpus": str(args.corpus),
            "pieces": len(pieces),
            "rejected_pieces": rejected,
            "shuffles": SHUFFLES,
            "observed": observed,
            "shuffled_mean": {key: statistics.mean(rates[key] for rates in shuffled) for key in observed},
            "shuffled_max": {key: max(rates[key] for rates in shuffled) for key in observed},
            "plr_moves": _move_counts(pieces),
        }
        save_json(report, args.output)
    except (OSError, ValueError, re.error) as error:
        parser.error(error_message(error))

    for key, value in observed.items():
        print(f"{key}: observed {value:.3f}, shuffled {report['shuffled_mean'][key]:.3f} "
              f"(max {report['shuffled_max'][key]:.3f})")
    print(f"PLR moves: {report['plr_moves']}; pieces {len(pieces)}, rejected {len(rejected)}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
