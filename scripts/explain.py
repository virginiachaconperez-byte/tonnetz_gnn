"""Measure explanations for every checkpoint of a cross-validation comparison.

Reads the fold datasets and checkpoints written by compare_seeds.py --folds,
explains validation predictions only, and writes results to a new directory.
"""

import argparse
import json
from pathlib import Path
import statistics

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.evaluation.explanations import explain_checkpoint
from tonnetz_gnn.evaluation.summary import FOLD_STD, PAIRED, per_fold


def _summarize(fold_means: dict[str, list[dict]], folds: list[list[str]], seeds: list[int]) -> dict:
    metrics = list(next(iter(fold_means.values()))[0])
    models = {
        name: {metric: per_fold([fold[metric] for fold in means]) for metric in metrics}
        for name, means in fold_means.items()
    }
    first, second = (fold_means[name] for name in PAIRED)
    paired = {
        metric: per_fold([one[metric] - other[metric] for one, other in zip(first, second, strict=True)])
        for metric in metrics
    }
    return {
        "folds": folds,
        "seeds": seeds,
        "split": "validation",
        "std": FOLD_STD,
        "models": models,
        "paired_difference": {"first": PAIRED[0], "second": PAIRED[1], **paired},
    }


def _explain_fold(runs: Path, output: Path, fold: str, name: str, seeds: list[int]) -> dict:
    """Explain one model's seeds on one fold and return the seed means."""
    dataset = runs / fold / "dataset.json"
    seed_metrics = []
    for seed in seeds:
        print(f"== {fold}: {name}, seed {seed}")
        run = Path(fold, name, f"seed-{seed}")
        report = explain_checkpoint(runs / run / "checkpoint.pt", dataset)
        save_json(report, output / run / "explanations.json")
        seed_metrics.append(report["metrics"])
    return {
        metric: statistics.mean(values[metric] for values in seed_metrics)
        for metric in seed_metrics[0]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Cross-validation output directory.")
    parser.add_argument("--output", type=Path, required=True, help="New explanation directory.")
    args = parser.parse_args()
    try:
        plan = json.loads((args.runs / "summary.json").read_text(encoding="utf-8"))
        args.output.mkdir(parents=True, exist_ok=False)
        fold_means = {name: [] for name in plan["models"]}
        folds = [f"fold-{number}" for number in range(1, len(plan["folds"]) + 1)]
        for fold in folds:
            for name in plan["models"]:
                means = _explain_fold(args.runs, args.output, fold, name, plan["seeds"])
                fold_means[name].append(means)
        summary = _summarize(fold_means, plan["folds"], plan["seeds"])
        save_json(summary, args.output / "summary.json")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(error_message(error))

    for name, metrics in summary["models"].items():
        cells = ", ".join(f"{metric} {values['mean']:.4f}" for metric, values in metrics.items())
        print(f"{name}: {cells}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
