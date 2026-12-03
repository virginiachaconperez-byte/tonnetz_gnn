"""Count chord changes that are single Tonnetz steps, for corpus analysis.

PLR moves join a major and a minor triad that share two tones; root steps by
a third or a fifth follow an edge of the pitch-class Tonnetz.
"""

from pathlib import Path
import random
import statistics

from tonnetz_gnn.data.harmonies import load_harmonies
from tonnetz_gnn.data.tonnetz import PITCH_CLASSES, PLR_OFFSETS

TRIADS = ("M", "m")
# Root steps along a pitch-class Tonnetz edge: minor third, major third, fifth.
TONNETZ_STEPS = {3, 4, 5, 7, 8, 9}


def piece_chords(path: Path) -> list[tuple[int, str, frozenset]]:
    """Chords in order, merging repeats that keep root, type and pitch content."""
    chords = []
    for harmony in load_harmonies(path):
        chord = (harmony.root, harmony.chord_type, frozenset(harmony.pitch_classes))
        if not chords or chords[-1] != chord:
            chords.append(chord)
    return chords


def plr_move(first: tuple, second: tuple) -> str | None:
    if {first[1], second[1]} != set(TRIADS):
        return None
    major, minor = (first, second) if first[1] == "M" else (second, first)
    offset = (minor[0] - major[0]) % PITCH_CLASSES
    return next((move for move, value in PLR_OFFSETS.items() if value == offset), None)


def move_rates(pieces: list[list[tuple]]) -> dict[str, float]:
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
                plr += plr_move(first, second) is not None
    if not triad_changes or not root_changes:
        raise ValueError("The corpus needs changes between triads and between roots")
    return {
        "plr_among_triad_changes": plr / triad_changes,
        "two_shared_tones": shared_two / changes,
        "root_step_on_tonnetz_edge": root_edges / root_changes,
    }


def move_counts(pieces: list[list[tuple]]) -> dict[str, int]:
    counts = dict.fromkeys(PLR_OFFSETS, 0)
    for chords in pieces:
        for first, second in zip(chords, chords[1:]):
            move = plr_move(first, second)
            if move is not None:
                counts[move] += 1
    return counts


def shuffled_rates(pieces: list[list[tuple]], shuffles: int) -> dict[str, dict[str, float]]:
    """Mean and maximum rates over shuffles that keep each piece's chords."""
    generator = random.Random(0)
    rates = [
        move_rates([generator.sample(chords, len(chords)) for chords in pieces])
        for _ in range(shuffles)
    ]
    return {
        "mean": {key: statistics.mean(rate[key] for rate in rates) for key in rates[0]},
        "max": {key: max(rate[key] for rate in rates) for key in rates[0]},
    }
