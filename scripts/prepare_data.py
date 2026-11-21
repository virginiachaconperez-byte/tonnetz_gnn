"""Prepare one configured piece as timed Tonnetz states."""

import argparse
import json
from pathlib import Path

from tonnetz_gnn.config import load_config
from tonnetz_gnn.data.notes import load_notes
from tonnetz_gnn.data.states import build_states
from tonnetz_gnn.data.tonnetz import build_tonnetz


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Input TOML file.")
    parser.add_argument("--output", type=Path, required=True, help="New prepared JSON file.")
    args = parser.parse_args()

    try:
        config = load_config(args.config)
        notes_file = Path(config.dataset_path) / "notes" / f"{config.piece}.notes.tsv"
        notes = load_notes(notes_file)
        states = build_states(notes)
        graph = build_tonnetz()
        state_data = [
            {
                "onset": str(state.onset),
                "duration": str(state.duration),
                "node_features": state.node_features,
            }
            for state in states
        ]
        content = {
            "config": config.model_dump(),
            "notes_file": str(notes_file),
            "time_unit": "quarter_note",
            "nodes": list(graph),
            "undirected_edges": [
                [node, neighbour]
                for node, neighbours in graph.items()
                for neighbour in neighbours if node < neighbour
            ],
            "states": state_data,
        }
        serialized = json.dumps(content, indent=2) + "\n"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as destination:
            destination.write(serialized)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Prepared {len(notes)} note rows as {len(states)} Tonnetz states.")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
