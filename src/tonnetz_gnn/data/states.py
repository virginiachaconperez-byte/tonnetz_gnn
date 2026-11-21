"""Convert score notes into timed signals on the twelve Tonnetz nodes."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction

from tonnetz_gnn.data.notes import Note


@dataclass(frozen=True)
class TonnetzState:
    """Binary node activity, ordered from C to B, at a score position."""

    onset: Fraction
    duration: Fraction
    node_features: tuple[int, ...]


def build_states(notes: list[Note]) -> list[TonnetzState]:
    """Split at note starts and ends; retain zero-duration notes as snapshots."""
    if not notes:
        raise ValueError("No notes to convert")

    changes = defaultdict(Counter)
    instantaneous = defaultdict(set)
    changes[Fraction(0)] = Counter()
    for note in notes:
        pitch_class = note.midi % 12
        if note.duration == 0:
            instantaneous[note.onset].add(pitch_class)
            continue
        changes[note.onset][pitch_class] += 1
        changes[note.onset + note.duration][pitch_class] -= 1

    times = sorted(changes.keys() | instantaneous.keys())
    active = Counter()
    states = []
    for index, onset in enumerate(times):
        active.update(changes[onset])
        features = tuple(int(active[pitch_class] > 0) for pitch_class in range(12))
        if onset in instantaneous:
            instant_features = tuple(
                int(active[pitch_class] > 0 or pitch_class in instantaneous[onset])
                for pitch_class in range(12)
            )
            states.append(TonnetzState(onset, Fraction(0), instant_features))
        if index + 1 < len(times):
            duration = times[index + 1] - onset
            states.append(TonnetzState(onset, duration, features))

    return states
