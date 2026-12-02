"""Evaluate a saved GRU on the configured validation or test pieces."""

import argparse
from pathlib import Path

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.evaluation.baseline import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Saved GRU checkpoint.")
    parser.add_argument("--dataset", type=Path, required=True, help="Prepared dataset JSON.")
    parser.add_argument("--output", type=Path, required=True, help="New evaluation JSON file.")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    args = parser.parse_args()
    try:
        report = evaluate_checkpoint(args.checkpoint, args.dataset, args.split)
        save_json(report, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(error_message(error))
    print(
        f"{args.split.capitalize()} accuracy: {report['gru']['accuracy']:.3f}; "
        f"top-3 accuracy: {report['gru']['top3_accuracy']:.3f}; "
        f"log loss: {report['gru']['log_loss']:.4f}"
    )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
