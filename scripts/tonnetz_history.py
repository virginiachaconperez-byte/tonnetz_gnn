"""Compare composers' use of Tonnetz steps with their dates of composition.

For each composer, the observed share of each Tonnetz measure minus its mean
over shuffled chord orders ("excess") shows how much the order of chords
prefers or avoids that step. Composers are dated by the median composition
year of their dated pieces; the trend is the rank correlation between date and
excess over composers with enough changes between triads.
"""

import argparse
import csv
from pathlib import Path
import re
import statistics

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.data.moves import TRIADS, move_rates, piece_chords, shuffled_rates

SHUFFLES = 200
MIN_TRIAD_CHANGES = 100


def _ranks(values: list[float]) -> list[float]:
    """Ranks from 1, with ties sharing their average rank."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            ranks[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def _spearman(first: list[float], second: list[float]) -> float:
    return statistics.correlation(_ranks(first), _ranks(second))


def _triad_changes(pieces: list[list[tuple]]) -> int:
    return sum(
        first[:2] != second[:2] and first[1] in TRIADS and second[1] in TRIADS
        for chords in pieces
        for first, second in zip(chords, chords[1:])
    )


def _composer_pieces(metadata: Path, excluded: re.Pattern) -> tuple[dict, dict, dict]:
    """Chord sequences and dated years per composer, and the rejected tables."""
    pieces: dict[str, list] = {}
    years: dict[str, list[int]] = {}
    rejected: dict[str, str] = {}
    corpus = metadata.parent
    with metadata.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            name = f"{row['corpus']}/{row['piece']}"
            table = corpus / row["corpus"] / "harmonies" / f"{row['piece']}.harmonies.tsv"
            if excluded.search(name):
                continue
            if not table.exists():
                rejected[name] = "no harmony annotations"
                continue
            try:
                chords = piece_chords(table)
            except ValueError as error:
                rejected[name] = str(error)
                continue
            composer = row["composer"].strip()
            pieces.setdefault(composer, []).append(chords)
            if row["composed_start"].strip().isdigit():
                years.setdefault(composer, []).append(int(row["composed_start"]))
    return pieces, years, rejected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="Corpus metadata TSV; its folder holds the subcorpora.",
    )
    parser.add_argument(
        "--exclude", default="^$", help="Regular expression of corpus/piece names to skip."
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSON file.")
    args = parser.parse_args()
    try:
        pieces, years, rejected = _composer_pieces(args.metadata, re.compile(args.exclude))
        composers = {}
        for composer, chords in pieces.items():
            if composer not in years or _triad_changes(chords) < MIN_TRIAD_CHANGES:
                continue
            observed = move_rates(chords)
            shuffled = shuffled_rates(chords, SHUFFLES)["mean"]
            composers[composer] = {
                "year": statistics.median(years[composer]),
                "pieces": len(chords),
                "triad_changes": _triad_changes(chords),
                "observed": observed,
                "shuffled_mean": shuffled,
                "excess": {key: observed[key] - shuffled[key] for key in observed},
            }
        if len(composers) < 3:
            raise ValueError("Fewer than three composers have enough dated pieces")
        dated = sorted(composers.items(), key=lambda item: item[1]["year"])
        measures = list(dated[0][1]["excess"])
        trend = {
            key: _spearman(
                [info["year"] for _, info in dated], [info["excess"][key] for _, info in dated]
            )
            for key in measures
        }
        report = {
            "metadata": str(args.metadata),
            "shuffles": SHUFFLES,
            "min_triad_changes": MIN_TRIAD_CHANGES,
            "rejected_pieces": rejected,
            "composers": dict(dated),
            "spearman_year_vs_excess": trend,
        }
        save_json(report, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    print(f"{'composer':30} year  pieces  " + "  ".join(f"{key[:14]:>14}" for key in measures))
    for composer, info in dated:
        cells = "  ".join(f"{100 * info['excess'][key]:+14.1f}" for key in measures)
        print(f"{composer:30} {info['year']:<5.0f} {info['pieces']:6}  {cells}")
    print("Spearman, year vs excess:", {key: round(value, 2) for key, value in trend.items()})
    print(f"Rejected tables: {len(rejected)}; saved to {args.output}")


if __name__ == "__main__":
    main()
