"""Read a DCML note table and summarize its score timing."""

import argparse
from pathlib import Path

from tonnetz_gnn.cli import error_message
from tonnetz_gnn.data.notes import load_notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes", type=Path, required=True, help="Input notes TSV file.")
    args = parser.parse_args()

    try:
        notes = load_notes(args.notes)
    except (OSError, ValueError) as error:
        parser.error(error_message(error))

    first_onset = min(note.onset for note in notes)
    last_end = max(note.onset + note.duration for note in notes)
    print(f"Loaded {len(notes)} note rows from {args.notes}")
    print(f"First note position: {first_onset} quarter-note units")
    print(f"Last note end: {last_end} quarter-note units")
    print(f"Grace note rows: {sum(note.gracenote is not None for note in notes)}")
    print(f"Tied note rows: {sum(note.tied is not None for note in notes)}")


if __name__ == "__main__":
    main()
