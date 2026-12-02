"""Train the configured predictor using only the training and validation pieces."""

import argparse
from pathlib import Path

from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import load_baseline_config
from tonnetz_gnn.training.baseline import fit_baseline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Baseline TOML file.")
    parser.add_argument("--dataset", type=Path, required=True, help="Prepared dataset JSON.")
    parser.add_argument("--output", type=Path, required=True, help="New experiment directory.")
    args = parser.parse_args()
    try:
        config = load_baseline_config(args.config)
        summary = fit_baseline(config, args.dataset, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(error_message(error))
    print(f"Saved checkpoint from epoch {summary['best_epoch']} to {args.output}")


if __name__ == "__main__":
    main()
