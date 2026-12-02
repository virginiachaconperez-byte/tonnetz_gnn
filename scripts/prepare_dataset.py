"""Prepare the configured sonatas in separate training, validation and test splits."""

import argparse
from pathlib import Path

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import load_baseline_config
from tonnetz_gnn.data.preparation import prepare_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Baseline TOML file.")
    parser.add_argument("--output", type=Path, required=True, help="New dataset JSON file.")
    args = parser.parse_args()

    try:
        config = load_baseline_config(args.config)
        content = prepare_dataset(config)
        save_json(content, args.output)
    except (OSError, ValueError) as error:
        parser.error(error_message(error))

    for name, pieces in content["splits"].items():
        count = sum(len(piece["examples"]) for piece in pieces)
        print(f"{name}: {len(pieces)} pieces, {count} prediction examples")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
