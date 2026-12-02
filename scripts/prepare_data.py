"""Prepare one configured piece as timed Tonnetz states."""

import argparse
from pathlib import Path

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import load_config
from tonnetz_gnn.data.preparation import prepare_piece
from tonnetz_gnn.data.tonnetz import build_tonnetz


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Input TOML file.")
    parser.add_argument("--output", type=Path, required=True, help="New prepared JSON file.")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        prepared = prepare_piece(Path(config.dataset_path), config.piece, config.context_length)
        graph = build_tonnetz()
        content = {
            **prepared,
            "config": config.model_dump(),
            "time_unit": "quarter_note",
            "prediction_task": "next_chord_before_reference_change",
            "nodes": list(graph),
            "undirected_edges": [
                [node, neighbour]
                for node, neighbours in graph.items()
                for neighbour in neighbours if node < neighbour
            ],
        }
        save_json(content, args.output)
    except (OSError, ValueError) as error:
        parser.error(error_message(error))

    print(f"Prepared {prepared['note_count']} note rows as {len(prepared['states'])} Tonnetz states.")
    print(
        f"Aligned {len(prepared['harmonies'])} reference chords "
        f"into {len(prepared['examples'])} prediction examples."
    )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
