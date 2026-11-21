"""Read DCML note tables without changing their score timing."""

import csv
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

REQUIRED_COLUMNS = {"midi", "quarterbeats", "duration_qb", "staff", "voice", "gracenote", "tied"}


@dataclass(frozen=True)
class Note:
    """A score note segment, with onset and duration in quarter-note units."""

    midi: int
    onset: Fraction
    duration: Fraction
    staff: int
    voice: int
    gracenote: str | None
    tied: int | None

    def __post_init__(self) -> None:
        if not 0 <= self.midi <= 127:
            raise ValueError("MIDI pitch must be between 0 and 127")
        if self.onset < 0 or self.duration < 0:
            raise ValueError("Onset and duration must be nonnegative")
        if self.staff < 1 or self.voice < 1:
            raise ValueError("Staff and voice must be positive integers")
        if self.tied not in (None, -1, 0, 1):
            raise ValueError("Tie marker must be blank, -1, 0 or 1")


def _parse_note(row: dict[str, str]) -> Note:
    if None in row or None in row.values():
        raise ValueError("Row does not match the header")
    return Note(
        midi=int(row["midi"]),
        onset=Fraction(row["quarterbeats"]),
        duration=Fraction(row["duration_qb"]),
        staff=int(row["staff"]),
        voice=int(row["voice"]),
        gracenote=row["gracenote"] or None,
        tied=int(row["tied"]) if row["tied"] else None,
    )


def load_notes(path: Path) -> list[Note]:
    """Load note rows in file order, preserving grace notes and tie markers."""
    notes = []
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t", strict=True)
        try:
            columns = reader.fieldnames
            if columns is None:
                raise ValueError("Missing table header")
            missing = REQUIRED_COLUMNS.difference(columns)
            if missing:
                raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
            if len(columns) != len(set(columns)):
                raise ValueError("Duplicate column names")

            for row in reader:
                notes.append(_parse_note(row))
        except (csv.Error, ValueError, ZeroDivisionError) as error:
            raise ValueError(f"{path}:{reader.line_num}: {error}") from error

    if not notes:
        raise ValueError(f"{path}: no note rows")
    return notes
