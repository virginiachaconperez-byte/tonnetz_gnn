"""Decode DCML harmony intervals into absolute reference chords.

Pitch features use fifths relative to the local tonic, as documented by ms3:
https://ms3.readthedocs.io/en/latest/manual/index.html
"""

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
import re

from tonnetz_gnn.data.tables import outside_timeline, read_rows

REQUIRED_COLUMNS = {
    "quarterbeats", "duration_qb", "label", "chord", "globalkey", "localkey",
    "root", "chord_type", "chord_tones", "added_tones",
}
NOTE_FIFTHS = {"F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5}
MAJOR_FIFTHS = {"I": 0, "II": 2, "III": 4, "IV": -1, "V": 1, "VI": 3, "VII": 5}
# duration_qb is a rounded decimal, e.g. 0.6666666666666643 for 2/3. Score
# durations have small denominators, so the nearest such fraction is exact.
MAX_DURATION_DENOMINATOR = 10_000
MINOR_FIFTHS = {"I": 0, "II": 2, "III": -3, "IV": -1, "V": 1, "VI": -4, "VII": -2}


@dataclass(frozen=True)
class Harmony:
    """A reference interval; pitch classes retain the piece's absolute key."""

    onset: Fraction
    duration: Fraction
    root: int
    chord_type: str
    pitch_classes: tuple[int, ...]
    source_label: str
    # Local tonic pitch class and mode, as annotated; used to probe models, not
    # stored in prepared datasets and not part of a chord's identity.
    local_key: tuple[int, str] | None = field(default=None, compare=False)


def _local_key(globalkey: str, localkey: str) -> tuple[int, bool]:
    """Local tonic in fifths from C, and whether that key is minor."""
    name = re.fullmatch(r"([A-Ga-g])(#*|b*)", globalkey)
    if name is None:
        raise ValueError(f"Invalid global key: {globalkey!r}")
    letter, accidentals = name.groups()
    tonic = NOTE_FIFTHS[letter.upper()]
    tonic += 7 * (accidentals.count("#") - accidentals.count("b"))
    minor = letter.islower()
    for component in reversed(localkey.split("/")):
        match = re.fullmatch(r"(#*|b*)([IViv]+)", component)
        if match is None:
            raise ValueError(f"Invalid local key: {localkey!r}")
        accidentals, numeral = match.groups()
        intervals = MINOR_FIFTHS if minor else MAJOR_FIFTHS
        if numeral.upper() not in intervals or not (numeral.isupper() or numeral.islower()):
            raise ValueError(f"Invalid local key: {localkey!r}")
        tonic += intervals[numeral.upper()]
        tonic += 7 * (accidentals.count("#") - accidentals.count("b"))
        minor = numeral.islower()
    return tonic, minor


def _parse_harmony(row: dict[str, str]) -> Harmony:
    onset = Fraction(row["quarterbeats"])
    duration = Fraction(row["duration_qb"]).limit_denominator(MAX_DURATION_DENOMINATOR)
    if onset < 0 or duration <= 0:
        raise ValueError("Chord onset must be nonnegative and duration must be positive")
    if not row["chord_type"].strip() or not row["chord_tones"].strip():
        raise ValueError("Chord type and chord tones are required")
    tonic, minor = _local_key(row["globalkey"], row["localkey"])
    chord_tones = [int(value) for value in row["chord_tones"].split(",")]
    added_tones = []
    if row["added_tones"].strip():
        added_tones = [int(value) for value in row["added_tones"].split(",")]
    pitches = tuple(sorted({7 * (tonic + tone) % 12 for tone in chord_tones + added_tones}))
    return Harmony(
        onset, duration, 7 * (tonic + int(row["root"])) % 12,
        row["chord_type"], pitches, row["label"],
        local_key=(7 * tonic % 12, "minor" if minor else "major"),
    )


def load_harmonies(path: Path) -> list[Harmony]:
    """Load contiguous chord intervals.

    Skipped rows: chords inside first endings, and zero-duration phrase or
    cadence markers (such as ``{`` or ``|HC``) that do not start a new chord.
    """
    harmonies = []
    for line, row in read_rows(path, REQUIRED_COLUMNS):
        try:
            if outside_timeline(row):
                continue
            marker = not row["chord"] and re.fullmatch(r"(?:[{}]|\|[A-Z]+)+", row["label"])
            if (
                marker
                and Fraction(row["duration_qb"]) == 0
                and Fraction(row["quarterbeats"]) >= 0
            ):
                continue
            if not row["chord"]:
                raise ValueError("Unsupported annotation without a chord")
            harmony = _parse_harmony(row)
            if harmonies and harmony.onset != harmonies[-1].onset + harmonies[-1].duration:
                raise ValueError("Chord intervals must be contiguous and ordered")
            harmonies.append(harmony)
        except (ValueError, ZeroDivisionError) as error:
            raise ValueError(f"{path}:{line}: {error}") from error
    if not harmonies:
        raise ValueError(f"{path}: no reference chords")
    return harmonies
