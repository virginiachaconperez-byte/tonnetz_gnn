"""Read DCML tables with file and line details on malformed input."""

from collections.abc import Iterator
import csv
from pathlib import Path


def _checked_row(row: dict[str, str]) -> dict[str, str]:
    if None in row or None in row.values():
        raise ValueError("Row does not match the header")
    return row


def outside_timeline(row: dict[str, str]) -> bool:
    """First-ending rows have no position on the corpus's quarterbeats timeline."""
    return not row["quarterbeats"].strip() and bool(row.get("volta", "").strip())


def read_rows(path: Path, required: set[str]) -> Iterator[tuple[int, dict[str, str]]]:
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t", strict=True)
        try:
            columns = reader.fieldnames
            if columns is None:
                raise ValueError("Missing table header")
            missing = required.difference(columns)
            if missing:
                raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
            if len(columns) != len(set(columns)):
                raise ValueError("Duplicate column names")
            for row in reader:
                yield reader.line_num, _checked_row(row)
        except (csv.Error, ValueError) as error:
            raise ValueError(f"{path}:{reader.line_num}: {error}") from error
