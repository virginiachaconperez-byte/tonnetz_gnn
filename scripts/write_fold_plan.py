"""Write a whole-work fold plan for subcorpora of a DCML corpus.

Rule, fixed before any run on these plans: keep the pieces with a valid name
(ASCII, as the configs require) whose harmony and note tables load and that
give at least one next-chord example; sort them by
subcorpus and name; a work is the name before the last hyphen, or before the
first underscore when there is no hyphen (Bach: BWV806_01_Prelude). Works
holding a test piece of the reserved plan go to the test split. The other
works are dealt round-robin into six groups; groups 1-5 are the folds and
group 6 joins the test split, which is never evaluated. Chord types are
listed from most to least frequent.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import tomllib

from pydantic import TypeAdapter

from tonnetz_gnn.artifacts import save_text
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import FoldPlan, Piece, load_fold_plan
from tonnetz_gnn.data.notes import load_notes
from tonnetz_gnn.data.preparation import prepare_piece, table_path

GROUPS = 6
CONTEXT = 8  # earlier chords per example, as in the model configs


def _work(piece: str) -> str:
    folder, _, name = piece.rpartition("/")
    stem = name.rsplit("-", 1)[0] if "-" in name else name.split("_", 1)[0]
    return f"{folder}/{stem}"


def _check(corpus: Path, piece: str) -> list[dict]:
    """The piece's chord records; raises ValueError or OSError for an unusable piece."""
    TypeAdapter(Piece).validate_python(piece)
    load_notes(table_path(corpus, "notes", piece))
    prepared = prepare_piece(corpus, piece, CONTEXT, "chords")
    if not prepared["examples"]:
        raise ValueError("no next-chord examples")
    return prepared["harmonies"]


def _scan(corpus: Path, subcorpora: list[str]) -> tuple[list[str], list[str], Counter]:
    """Usable pieces in order, excluded pieces with reasons, and chord-type counts."""
    usable, rejected, types = [], [], Counter()
    tables = [
        table
        for subcorpus in sorted(subcorpora)
        for table in sorted((corpus / subcorpus / "harmonies").glob("*.harmonies.tsv"))
    ]
    for table in tables:
        piece = f"{table.parent.parent.name}/{table.name.removesuffix('.harmonies.tsv')}"
        try:
            harmonies = _check(corpus, piece)
        except (OSError, ValueError) as error:
            rejected.append(f"{piece}: {' '.join(error_message(error).split())}")
            continue
        usable.append(piece)
        types.update(harmony["chord_type"] for harmony in harmonies)
    return usable, rejected, types


def _toml_list(pieces: list[str]) -> str:
    return "[\n" + "".join(f'    "{piece}",\n' for piece in pieces) + "]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--subcorpora", required=True, help="Comma-separated folder names.")
    parser.add_argument("--reserve", type=Path, help="Plan whose test pieces stay in the test split.")
    parser.add_argument("--output", type=Path, required=True, help="New TOML plan.")
    args = parser.parse_args()
    try:
        reserved = set(load_fold_plan(args.reserve).test_pieces) if args.reserve else set()
        subcorpora = args.subcorpora.split(",")
        usable, rejected, types = _scan(args.corpus, subcorpora)
        lost = [p for p in reserved if p.split("/")[0] in subcorpora and p not in usable]
        if lost:
            raise ValueError(f"Reserved test pieces missing or unusable: {', '.join(lost)}")
        held = {_work(piece) for piece in usable if piece in reserved}
        works = sorted({_work(piece) for piece in usable} - held)
        group_of = {work: index % GROUPS for index, work in enumerate(works)}
        groups = [[p for p in usable if group_of.get(_work(p)) == index] for index in range(GROUPS)]
        test = [piece for piece in usable if _work(piece) in held] + groups[-1]
        lines = [
            f"# Written by scripts/write_fold_plan.py from {args.corpus}, subcorpora",
            f"# {args.subcorpora}; reserved test pieces from {args.reserve}.",
            f"# {len(usable)} usable pieces in {len(works) + len(held)} works.",
            *(f"# Excluded: {reason}" for reason in rejected),
            f"dataset_path = {json.dumps(str(args.corpus))}",  # a JSON string is a valid TOML string
            "chord_types = [" + ", ".join(f'"{kind}"' for kind, _ in types.most_common()) + "]",
            f"test_pieces = {_toml_list(test)}",
            "folds = [\n" + "".join(f"{_toml_list(group)},\n" for group in groups[:-1]) + "]",
        ]
        text = "\n".join(lines) + "\n"
        FoldPlan.model_validate(tomllib.loads(text))
        save_text(text, args.output)
    except (OSError, ValueError) as error:
        parser.error(error_message(error))
    print(f"{len(usable)} pieces, {len(rejected)} excluded, {len(test)} test; saved {args.output}")


if __name__ == "__main__":
    main()
