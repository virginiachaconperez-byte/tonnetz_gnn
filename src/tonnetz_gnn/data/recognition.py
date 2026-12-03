"""Describe the notes that sound during each labelled chord, for chord recognition."""

from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

from tonnetz_gnn.data.harmonies import Harmony
from tonnetz_gnn.data.notes import Note
from tonnetz_gnn.data.tonnetz import PITCH_CLASSES


@dataclass(frozen=True)
class ChordNotes:
    """Share of the chord's duration each pitch class sounds, and the lowest note."""

    activity: tuple[float, ...]
    bass: int
    harmony: Harmony


def chord_notes(notes: list[Note], harmonies: list[Harmony]) -> Iterator[ChordNotes]:
    """Yield the sounding notes of each chord; chords over silence are skipped."""
    ordered = sorted(notes, key=lambda note: note.onset)
    longest = max((note.duration for note in ordered), default=Fraction(0))
    start = 0
    for harmony in harmonies:
        end = harmony.onset + harmony.duration
        while start < len(ordered) and ordered[start].onset + longest <= harmony.onset:
            start += 1
        sounding = [0.0] * PITCH_CLASSES
        lowest = None
        for note in ordered[start:]:
            if note.onset >= end:
                break
            overlap = min(note.onset + note.duration, end) - max(note.onset, harmony.onset)
            if overlap <= 0:
                continue
            sounding[note.midi % PITCH_CLASSES] += float(overlap / harmony.duration)
            lowest = note.midi if lowest is None else min(lowest, note.midi)
        if lowest is not None:
            yield ChordNotes(
                tuple(min(share, 1.0) for share in sounding), lowest % PITCH_CLASSES, harmony
            )
