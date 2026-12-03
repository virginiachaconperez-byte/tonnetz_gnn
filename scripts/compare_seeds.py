"""Train and validate each chord model with the same five seeds, then summarize.

With --folds, repeat the comparison once per held-out group of sonatas. With
--graphs, compare one base config under several pitch-class graphs instead;
with --models, compare the named configs, pairing the first two.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import BaselineConfig, load_baseline_config, load_fold_plan, load_graph_plan
from tonnetz_gnn.data.preparation import prepare_dataset
from tonnetz_gnn.evaluation.baseline import evaluate_checkpoint
from tonnetz_gnn.evaluation.summary import FOLD_STD, PAIRED, per_fold, spread
from tonnetz_gnn.training.baseline import fit_baseline

# Fixed before the first multi-seed run. Seed 42 is excluded because its
# validation results were already inspected.
SEEDS = (1, 2, 3, 4, 5)
CONFIGS = ("chord-transposed", "tonnetz-gru", "node-gru")
METRICS = ("accuracy", "top3_accuracy", "log_loss", "change_accuracy")


def _summarize(results: dict[str, dict[int, dict]], overrides: dict, pair: tuple[str, str]) -> dict:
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
    first, second = (results[name] for name in pair)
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
        "paired_difference": {"first": pair[0], "second": pair[1], **paired},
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
            change_accuracy = report["label_changes"]["gru"]["accuracy"]
            results[name][seed] = {**report["gru"], "change_accuracy": change_accuracy}
    return results


def _across_folds(fold_summaries: list[dict]) -> dict:
    """Treat each fold's seed mean as one value, so folds of pieces are the unit."""
    models = {}
    for name in fold_summaries[0]["models"]:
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
        "paired_difference": {**fold_summaries[0]["paired_difference"], **paired},
    }


def _run_fold(
    configs: dict[str, BaselineConfig], overrides: dict, split_overrides: dict,
    fold_dir: Path, pair: tuple[str, str],
) -> dict:
    """Prepare one fold's dataset, train every model on it and summarize the seeds."""
    first_config = next(iter(configs.values()))
    data_config = BaselineConfig.model_validate({**first_config.model_dump(), **split_overrides})
    dataset = fold_dir / "dataset.json"
    save_json(prepare_dataset(data_config), dataset)

    results = _train_models(configs, {**overrides, **split_overrides}, dataset, fold_dir)
    held_out = split_overrides["validation_pieces"]
    summary = {"validation_pieces": held_out, **_summarize(results, overrides, pair)}
    save_json(summary, fold_dir / "summary.json")
    return summary


def _first_sonatas(pieces: list[str], count: int | None) -> list[str]:
    """All movements of the first sonatas in catalogue order, or every piece.

    shortcut: the order reads Mozart catalogue numbers (K279), so N only works
    with Mozart folds; give other corpora an explicit order before using it.
    """
    if count is None:
        return pieces
    sonatas = sorted({piece.rsplit("-", 1)[0] for piece in pieces}, key=lambda name: int(name[1:]))
    kept = set(sonatas[:count])
    return [piece for piece in pieces if piece.rsplit("-", 1)[0] in kept]


def _cross_validate(
    configs: dict[str, BaselineConfig], overrides: dict, folds_path: Path, output: Path,
    pair: tuple[str, str], jobs: int, train_sonatas: int | None,
) -> dict:
    """Each run seeds itself and uses one thread, so parallel folds give the same results."""
    plan = load_fold_plan(folds_path)
    fold_jobs = []
    for number, held_out in enumerate(plan.folds, start=1):
        others = [piece for fold in plan.folds if fold != held_out for piece in fold]
        split_overrides = {
            "train_pieces": _first_sonatas(others, train_sonatas),
            "validation_pieces": held_out,
            "test_pieces": plan.test_pieces,
            "chord_types": plan.chord_types,
        }
        if plan.dataset_path is not None:
            split_overrides["dataset_path"] = plan.dataset_path
        fold_jobs.append((configs, overrides, split_overrides, output / f"fold-{number}", pair))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        fold_summaries = list(pool.map(_run_fold, *zip(*fold_jobs)))
    return _across_folds(fold_summaries)


def _models(
    directory: Path, graphs_path: Path | None, names: list[str] | None,
) -> tuple[dict[str, BaselineConfig], tuple]:
    """The configs to compare and the pair whose per-seed differences are reported."""
    if graphs_path is None:
        names = names or list(CONFIGS)
        if len(names) < 2:
            raise ValueError("Compare at least two models")
        configs = {name: load_baseline_config(directory / f"{name}.toml") for name in names}
        return configs, PAIRED if names == list(CONFIGS) else tuple(names[:2])
    plan = load_graph_plan(graphs_path)
    base = load_baseline_config(directory / f"{plan.base}.toml").model_dump()
    configs = {
        name: BaselineConfig.model_validate({**base, "graph_intervals": intervals})
        for name, intervals in plan.graphs.items()
    }
    return configs, tuple(plan.paired)


def _chord_models(
    directory: Path, graphs_path: Path | None, names: list[str] | None,
) -> tuple[dict[str, BaselineConfig], tuple]:
    """Fail before training: the label-change metric exists only for chord inputs."""
    configs, pair = _models(directory, graphs_path, names)
    note_models = [name for name, config in configs.items() if config.input_representation != "chords"]
    if note_models:
        raise ValueError(f"Seed comparisons need chord inputs; not: {', '.join(note_models)}")
    return configs, pair


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="Prepared chord dataset JSON.")
    source.add_argument("--folds", type=Path, help="Fold plan TOML; prepares one dataset per fold.")
    parser.add_argument("--output", type=Path, required=True, help="New comparison directory.")
    parser.add_argument("--configs", type=Path, default=Path("configs"), help="Config directory.")
    parser.add_argument("--epochs", type=int, help="Override the epoch count of every config.")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--graphs", type=Path, help="Graph plan TOML; replaces the three models.")
    models.add_argument("--models", help="Comma-separated config names; the first two are paired.")
    parser.add_argument("--jobs", type=int, default=1, help="Folds trained in parallel processes.")
    parser.add_argument(
        "--train-sonatas", type=int, help="With --folds, train on only the first N other sonatas.",
    )
    args = parser.parse_args()
    if args.train_sonatas is not None and (args.folds is None or args.train_sonatas < 1):
        parser.error("--train-sonatas needs --folds and a count of at least 1")
    try:
        names = args.models.split(",") if args.models else None
        configs, pair = _chord_models(args.configs, args.graphs, names)
        args.output.mkdir(parents=True, exist_ok=False)
        overrides = {} if args.epochs is None else {"epochs": args.epochs}
        if args.folds is None:
            results = _train_models(configs, overrides, args.dataset, args.output)
            summary = _summarize(results, overrides, pair)
        else:
            summary = _cross_validate(
                configs, overrides, args.folds, args.output, pair, args.jobs, args.train_sonatas,
            )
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
