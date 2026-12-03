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
import re

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.data.moves import move_counts, move_rates, piece_chords, shuffled_rates

SHUFFLES = 200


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
                pieces.append(piece_chords(path))
            except ValueError as error:
                rejected[name] = str(error)
        if not pieces:
            raise ValueError(f"No usable harmony tables under {args.corpus}")
        observed = move_rates(pieces)
        shuffled = shuffled_rates(pieces, SHUFFLES)
        report = {
            "corpus": str(args.corpus),
            "pieces": len(pieces),
            "rejected_pieces": rejected,
            "shuffles": SHUFFLES,
            "observed": observed,
            "shuffled_mean": shuffled["mean"],
            "shuffled_max": shuffled["max"],
            "plr_moves": move_counts(pieces),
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
