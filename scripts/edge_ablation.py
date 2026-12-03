"""Switch off Tonnetz edge types in trained equivariant models and measure the drop.

The Tonnetz joins pitch classes by minor thirds (3 semitones), major thirds
(4) and fifths (5 up, which is 7 down). Each trained model is evaluated with
its graph replaced by the Tonnetz without one edge type, and without edges,
keeping the trained weights. A larger drop means the model relies more on
that kind of connection.
"""

import argparse
from pathlib import Path
import statistics

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.evaluation.baseline import load_run
from tonnetz_gnn.evaluation.metrics import prediction_metrics
from tonnetz_gnn.evaluation.summary import per_fold
from tonnetz_gnn.models.equivariant import circulant_mean

VARIANTS = {
    "tonnetz": [3, 4, 5],
    "without fifths": [3, 4],
    "without major thirds": [3, 5],
    "without minor thirds": [4, 5],
    "no edges": [],
}


def _ablate(checkpoint: Path, dataset: Path) -> dict[str, dict[str, float]]:
    _, model, config, _, _, split = load_run(checkpoint, dataset, "validation")
    if (
        config.architecture != "equivariant"
        or sorted(config.graph_intervals) != VARIANTS["tonnetz"]
    ):
        raise ValueError(f"{checkpoint} is not an equivariant Tonnetz model")
    results = {}
    for variant, intervals in VARIANTS.items():
        model.aggregation.copy_(circulant_mean(intervals))
        results[variant] = prediction_metrics(
            model.predict_logits(split.inputs, split.lengths), split.targets
        )
    return results


def _mean_over(runs: list[dict], variant: str) -> dict[str, float]:
    return {
        metric: statistics.mean(run[variant][metric] for run in runs) for metric in runs[0][variant]
    }


def _across_folds(fold_means: list[dict], variant: str) -> dict:
    metrics = fold_means[0][variant]
    return {metric: per_fold([fold[variant][metric] for fold in fold_means]) for metric in metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, required=True, help="Graph comparison folder with fold-N/tonnetz."
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSON file.")
    args = parser.parse_args()
    try:
        folds = sorted(args.runs.glob("fold-*"), key=lambda path: int(path.name.split("-")[1]))
        if not folds:
            raise ValueError(f"No fold folders under {args.runs}")
        fold_means = []
        for fold in folds:
            runs = [
                _ablate(path / "checkpoint.pt", fold / "dataset.json")
                for path in sorted((fold / "tonnetz").glob("seed-*"))
            ]
            fold_means.append({variant: _mean_over(runs, variant) for variant in VARIANTS})
        summary = {variant: _across_folds(fold_means, variant) for variant in VARIANTS}
        save_json({"runs": str(args.runs), "variants": VARIANTS, "summary": summary}, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    for variant, metrics in summary.items():
        accuracy = metrics["accuracy"]
        print(
            f"{variant:22} accuracy {100 * accuracy['mean']:6.2f} ± {100 * accuracy['std']:.2f}, "
            f"log loss {metrics['log_loss']['mean']:.3f}"
        )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
