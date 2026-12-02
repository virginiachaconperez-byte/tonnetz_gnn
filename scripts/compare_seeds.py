"""Train and validate each chord model with the same five seeds, then summarize.

With --folds, repeat the comparison once per held-out group of sonatas.
"""

import argparse
from pathlib import Path

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import BaselineConfig, load_baseline_config, load_fold_plan
from tonnetz_gnn.data.preparation import prepare_dataset
from tonnetz_gnn.evaluation.baseline import evaluate_checkpoint
from tonnetz_gnn.evaluation.summary import FOLD_STD, PAIRED, per_fold, spread
from tonnetz_gnn.training.baseline import fit_baseline

# Fixed before the first multi-seed run. Seed 42 is excluded because its
# validation results were already inspected.
SEEDS = (1, 2, 3, 4, 5)
CONFIGS = ("chord-transposed", "tonnetz-gru", "node-gru")
METRICS = ("accuracy", "top3_accuracy", "log_loss")


def _summarize(results: dict[str, dict[int, dict]], overrides: dict) -> dict:
    models = {
        name: {
            metric: {
                "per_seed": {str(seed): runs[seed][metric] for seed in SEEDS},
                **spread([runs[seed][metric] for seed in SEEDS]),
            }
            for metric in METRICS
        }
        for name, runs in results.items()
    }
    first, second = (results[name] for name in PAIRED)
    paired = {}
    for metric in METRICS:
        differences = [first[seed][metric] - second[seed][metric] for seed in SEEDS]
        paired[metric] = {
            "per_seed": dict(zip(map(str, SEEDS), differences, strict=True)),
            **spread(differences),
        }
    accuracy_gaps = paired["accuracy"]["per_seed"].values()
    loss_gaps = paired["log_loss"]["per_seed"].values()
    paired["accuracy"]["first_higher_seeds"] = sum(gap > 0 for gap in accuracy_gaps)
    paired["log_loss"]["first_lower_seeds"] = sum(gap < 0 for gap in loss_gaps)
    return {
        "seeds": list(SEEDS),
        "split": "validation",
        "epochs": overrides.get("epochs", "from each config"),
        "std": "sample standard deviation across seeds (n - 1)",
        "models": models,
        "paired_difference": {"first": PAIRED[0], "second": PAIRED[1], **paired},
    }


def _train_models(
    configs: dict[str, BaselineConfig], overrides: dict, dataset: Path, output: Path,
) -> dict[str, dict[int, dict]]:
    results = {}
    for name, base in configs.items():
        results[name] = {}
        for seed in SEEDS:
            print(f"== {output.name}: {name}, seed {seed}")
            settings = {**base.model_dump(), **overrides, "seed": seed}
            config = BaselineConfig.model_validate(settings)
            run = output / name / f"seed-{seed}"
            fit_baseline(config, dataset, run)
            report = evaluate_checkpoint(run / "checkpoint.pt", dataset, "validation")
            save_json(report, run / "validation.json")
            results[name][seed] = report["gru"]
    return results


def _across_folds(fold_summaries: list[dict]) -> dict:
    """Treat each fold's seed mean as one value, so folds of pieces are the unit."""
    models = {}
    for name in CONFIGS:
        models[name] = {}
        for metric in METRICS:
            means = [fold["models"][name][metric]["mean"] for fold in fold_summaries]
            models[name][metric] = per_fold(means)
    paired = {}
    for metric in METRICS:
        gaps = [fold["paired_difference"][metric]["mean"] for fold in fold_summaries]
        paired[metric] = per_fold(gaps)
    paired["accuracy"]["first_higher_folds"] = sum(gap > 0 for gap in paired["accuracy"]["per_fold"])
    paired["log_loss"]["first_lower_folds"] = sum(gap < 0 for gap in paired["log_loss"]["per_fold"])
    return {
        "folds": [fold["validation_pieces"] for fold in fold_summaries],
        "seeds": list(SEEDS),
        "epochs": fold_summaries[0]["epochs"],
        "std": FOLD_STD,
        "models": models,
        "paired_difference": {"first": PAIRED[0], "second": PAIRED[1], **paired},
    }


def _cross_validate(
    configs: dict[str, BaselineConfig], overrides: dict, folds_path: Path, output: Path,
) -> dict:
    plan = load_fold_plan(folds_path)
    fold_summaries = []
    for number, held_out in enumerate(plan.folds, start=1):
        train_pieces = [piece for fold in plan.folds if fold != held_out for piece in fold]
        split_overrides = {
            "train_pieces": train_pieces,
            "validation_pieces": held_out,
            "test_pieces": plan.test_pieces,
            "chord_types": plan.chord_types,
        }
        first_config = configs[CONFIGS[0]]
        data_config = BaselineConfig.model_validate({**first_config.model_dump(), **split_overrides})
        fold_dir = output / f"fold-{number}"
        dataset = fold_dir / "dataset.json"
        save_json(prepare_dataset(data_config), dataset)

        results = _train_models(configs, {**overrides, **split_overrides}, dataset, fold_dir)
        summary = {"validation_pieces": held_out, **_summarize(results, overrides)}
        save_json(summary, fold_dir / "summary.json")
        fold_summaries.append(summary)
    return _across_folds(fold_summaries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="Prepared chord dataset JSON.")
    source.add_argument("--folds", type=Path, help="Fold plan TOML; prepares one dataset per fold.")
    parser.add_argument("--output", type=Path, required=True, help="New comparison directory.")
    parser.add_argument("--configs", type=Path, default=Path("configs"), help="Config directory.")
    parser.add_argument("--epochs", type=int, help="Override the epoch count of every config.")
    args = parser.parse_args()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        configs = {name: load_baseline_config(args.configs / f"{name}.toml") for name in CONFIGS}
        overrides = {} if args.epochs is None else {"epochs": args.epochs}
        if args.folds is None:
            results = _train_models(configs, overrides, args.dataset, args.output)
            summary = _summarize(results, overrides)
        else:
            summary = _cross_validate(configs, overrides, args.folds, args.output)
        save_json(summary, args.output / "summary.json")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(error_message(error))

    for name, metrics in summary["models"].items():
        cells = ", ".join(
            f"{metric} {values['mean']:.4f} ± {values['std']:.4f}" for metric, values in metrics.items()
        )
        print(f"{name}: {cells}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
