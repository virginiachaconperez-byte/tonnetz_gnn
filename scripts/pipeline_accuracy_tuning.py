"""Pipeline follow-up: tune peak picking for chord accuracy, not segmentation.

Fixed before the first run, after pipeline.py found one segment per beat ahead
of both peak-picking segmenters (63.2% against 56.5% on Mozart) when their
settings were chosen for a balanced segmentation score.
Everything is as in pipeline.py: folds, recognisers, seeds, epochs, the
epoch-selection fold, the grid of thresholds and minimum distances, and the
metrics. Only the choice of grid point changes. For each held-out fold, each
recogniser and each change score, it is the point with the highest seed-mean
time-weighted accuracy on the epoch-selection fold, scored with that fold's
models. No model trains on that fold, which also chose the epochs. Ties go to
the smaller distance, then the lower threshold.
Hypotheses:
  H3c with accuracy tuning, tonal-centroid segmentation gives higher accuracy
      than pitch-class segmentation on Mozart, for each recogniser: the mean
      paired difference across folds is above zero and it is positive in at
      least 4 of 5 folds.
  H3d with accuracy tuning, tonal-centroid segmentation gives higher accuracy
      than one segment per beat on Mozart, for each recogniser, by the same
      criterion.
The Romantic shift test (groups 1-5) is checked with the same criteria, as a
secondary test.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import statistics

import torch

from pipeline import (
    CORPORA,
    DISTANCES,
    LAYERS,
    PEAK_SEGMENTERS,
    QUANTILES,
    RECOGNISERS,
    _accuracy,
    _load,
    _merge,
    _paired,
    _predict,
    _segmentation,
    _segmented,
)
from recognition import EPOCHS, SEEDS, _build, _examples, _fit
from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import load_fold_plan
from tonnetz_gnn.evaluation.summary import per_fold

COMPARED = (*PEAK_SEGMENTERS, "beat")
HYPOTHESES = {"H3c": ("tonal centroid", "pitch class"), "H3d": ("tonal centroid", "beat")}


def _grid(pieces: list, segmenter: str) -> list[dict]:
    """The grid of pipeline.py: thresholds are quantiles of the training scores."""
    ranked = sorted(score for piece in pieces for score in piece.scores[segmenter])
    return [
        {"distance": distance, "quantile": quantile, "threshold": ranked[int(quantile * len(ranked))]}
        for distance in DISTANCES
        for quantile in QUANTILES
    ]


def _train_and_score(
    train: dict, validation: dict, inner: list, grids: dict, chord_types: list[str], epochs: int
) -> tuple[dict, dict]:
    """Weights of every recogniser and seed, and the seed-mean accuracy of each grid point."""
    torch.set_num_threads(1)
    segmented = {
        (segmenter, index): _segmented(inner, segmenter, setting)
        for segmenter, grid in grids.items()
        for index, setting in enumerate(grid)
    }
    inputs = {key: torch.tensor(part["nodes"]) for key, part in segmented.items()}
    networks = {
        model: [
            _fit(
                model, intervals, seed, train, validation, len(chord_types), epochs,
                directional=True, layers=LAYERS,
            )
            for seed in SEEDS
        ]
        for model, intervals in RECOGNISERS.items()
    }
    states = {model: [network.state_dict() for network in seeds] for model, seeds in networks.items()}
    scores = {
        model: _seed_mean_accuracies(seeds, model, segmented, inputs, chord_types)
        for model, seeds in networks.items()
    }
    return states, scores


def _seed_mean_accuracies(networks: list, model: str, parts: dict, inputs: dict, chord_types) -> dict:
    """Accuracy of each segmented part, averaged over the networks of the five seeds."""
    predictions = [_predict(network, model, inputs) for network in networks]
    return {
        key: statistics.mean(_accuracy(part, seed[key], chord_types) for seed in predictions)
        for key, part in parts.items()
    }


def _test(states: dict, settings: dict, tested: dict, chord_types: list[str]) -> dict:
    """Accuracy and segmentation on the held-out fold and the Romantic pieces."""
    results = {corpus: {model: {} for model in RECOGNISERS} for corpus in CORPORA}
    for model, intervals in RECOGNISERS.items():
        networks = [_restore(model, intervals, state, chord_types) for state in states[model]]
        for corpus, pieces in tested.items():
            for segmenter in COMPARED:
                part = _segmented(pieces, segmenter, settings[model].get(segmenter))
                results[corpus][model][segmenter] = _scored(networks, model, part, chord_types)
    return results


def _scored(networks: list, model: str, part: dict, chord_types: list[str]) -> dict:
    inputs = {"part": torch.tensor(part["nodes"])}
    accuracy = _seed_mean_accuracies(networks, model, {"part": part}, inputs, chord_types)
    return {"accuracy": accuracy["part"], **_segmentation(part["pieces"], part["estimates"])}


def _restore(model: str, intervals, state: dict, chord_types: list[str]) -> torch.nn.Module:
    network = _build(model, intervals, len(chord_types), True, LAYERS)
    network.load_state_dict(state)
    return network.eval()


def _summary(folds: list[dict]) -> dict:
    accuracy = {
        corpus: {
            model: {
                segmenter: per_fold(
                    [fold["results"][corpus][model][segmenter]["accuracy"] for fold in folds]
                )
                for segmenter in COMPARED
            }
            for model in RECOGNISERS
        }
        for corpus in CORPORA
    }
    hypotheses = {}
    for corpus in CORPORA:
        hypotheses[corpus] = {}
        for name, (first, second) in HYPOTHESES.items():
            gaps = {
                model: _paired(
                    accuracy[corpus][model][first]["per_fold"],
                    accuracy[corpus][model][second]["per_fold"],
                )
                for model in RECOGNISERS
            }
            hypotheses[corpus][f"{name} {first} - {second}"] = gaps
            hypotheses[corpus][f"{name} holds"] = all(
                gap["mean"] > 0 and sum(value > 0 for value in gap["per_fold"]) >= 4
                for gap in gaps.values()
            )
    return {"accuracy": accuracy, "hypotheses": hypotheses}


def _chosen(grids: dict, scores: dict) -> dict:
    """Best grid point per recogniser and change score; max keeps the first of equal scores."""
    settings = {}
    for model, by_point in scores.items():
        settings[model] = {}
        for segmenter, grid in grids.items():
            best = max(range(len(grid)), key=lambda index: by_point[(segmenter, index)])
            settings[model][segmenter] = {**grid[best], "inner_accuracy": by_point[(segmenter, best)]}
    return settings


def _readable(settings: dict) -> dict:
    """Settings with each distance written as a fraction string, for JSON."""
    return {
        model: {name: {**value, "distance": str(value["distance"])} for name, value in chosen.items()}
        for model, chosen in settings.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, default=Path("configs/folds-all-movements.toml"))
    parser.add_argument("--shift-folds", type=Path, default=Path("configs/folds-romantic.toml"))
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/dcml-mozart"))
    parser.add_argument("--output", type=Path, required=True, help="New results directory.")
    parser.add_argument("--jobs", type=int, default=4, help="Folds trained in parallel processes.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="60 in the fixed design.")
    args = parser.parse_args()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        plan, shift = load_fold_plan(args.folds), load_fold_plan(args.shift_folds)
        types = plan.chord_types
        mozart = [[_load(args.corpus, piece) for piece in fold] for fold in plan.folds]
        romantic = [
            _load(Path(shift.dataset_path), piece) for fold in shift.folds for piece in fold
        ]
        examples = [_examples(args.corpus, fold, types) for fold in plan.folds]
        jobs, grids = [], []
        for held_out in range(len(mozart)):
            inner = (held_out + 1) % len(mozart)
            training = [
                piece for number, fold in enumerate(mozart) if number != held_out for piece in fold
            ]
            grids.append({name: _grid(training, name) for name in PEAK_SEGMENTERS})
            others = [number for number in range(len(mozart)) if number not in (held_out, inner)]
            train = _merge([examples[number] for number in others])
            jobs.append((train, examples[inner], mozart[inner], grids[-1]))
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [
                pool.submit(_train_and_score, *job, types, args.epochs) for job in jobs
            ]
            trained = [future.result() for future in futures]
        folds = []
        for held_out, ((states, scores), grid) in enumerate(zip(trained, grids, strict=True)):
            settings = _chosen(grid, scores)
            tested = dict(zip(CORPORA, (mozart[held_out], romantic), strict=True))
            folds.append(
                {
                    "held_out": held_out + 1,
                    "tuning_fold": (held_out + 1) % len(mozart) + 1,
                    "settings": _readable(settings),
                    "results": _test(states, settings, tested, types),
                }
            )
            print(f"fold {held_out + 1}: {folds[-1]['settings']}", flush=True)
        report = {"design": __doc__, "epochs": args.epochs, "folds": folds, **_summary(folds)}
        save_json(report, args.output / "summary.json")
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    for corpus in CORPORA:
        for segmenter in COMPARED:
            cells = "  ".join(
                f"{model} {100 * report['accuracy'][corpus][model][segmenter]['mean']:5.1f}"
                for model in RECOGNISERS
            )
            print(f"{corpus:9} {segmenter:15} {cells}")
        verdict = report["hypotheses"][corpus]
        print(f"{corpus:9} H3c {verdict['H3c holds']}  H3d {verdict['H3d holds']}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
