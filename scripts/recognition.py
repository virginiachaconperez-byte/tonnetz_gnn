"""Recognise each labelled chord from the notes that sound during it.

Fixed before the first run. Hypotheses:
  H1 on real scores, the Tonnetz graph beats the fifths-only graph and no graph;
  H2 its advantage grows when a chord tone is removed or a non-chord tone added;
  H3 the tonal centroid beats the plain pitch-class profile when models trained
     on Mozart are tested on the Romantic piano corpus.
Follow-up, fixed after the first run showed that averaging neighbours cannot
tell a major third from a minor third: --directional gives each step direction
its own weights. Its hypotheses: H1' the Tonnetz graph beats fifths only and
steps 2-4-5 on real scores; H2' its lead grows when a chord tone is removed or
a non-chord tone added. The first run stays reported as it is.
Second follow-up, --graphs with --directional: the ten graphs whose pitch
classes have six neighbours (three of the steps 1-5), all with the same number
of parameters. H1'' the Tonnetz has the highest accuracy on real scores among
them; H2'' it also ranks first when a tone is removed or added.
Third follow-up, the same ten graphs with --layers 1: a single layer lets a
pitch class see only its direct neighbours, and only the Tonnetz has both
thirds and the fifth among them, the intervals of a major or minor triad.
H1''' with one layer the Tonnetz has the highest mean accuracy on real scores
among the ten graphs and beats each of the other nine in at least 4 of 5 folds.
Each fold of configs/folds-all-movements.toml is held out once; seeds 1-5;
60 epochs; the epoch with the lowest validation log loss is kept.
--checkpoints saves every trained network for later explanation, and --seeds
trains only the listed seeds; neither changes how a network is trained. Profile
models train on twelve transpositions with batches of 384, graph models on the
original keys with batches of 32, so both make the same number of updates.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
import math
from pathlib import Path
import statistics

import torch
from torch.nn import functional

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import load_fold_plan, load_graph_plan
from tonnetz_gnn.data.harmonies import load_harmonies
from tonnetz_gnn.data.notes import load_notes
from tonnetz_gnn.data.preparation import table_path
from tonnetz_gnn.data.recognition import chord_notes
from tonnetz_gnn.data.tonnetz import PITCH_CLASSES, tonal_centroid
from tonnetz_gnn.evaluation.metrics import prediction_metrics
from tonnetz_gnn.evaluation.summary import per_fold
from tonnetz_gnn.models.recognition import (
    DirectionalGraphRecognizer,
    GraphRecognizer,
    ProfileClassifier,
)
from tonnetz_gnn.training.data import transpose_classes

SEEDS = (1, 2, 3, 4, 5)
EPOCHS = 60
LEARNING_RATE = 0.001
GRAPH_HIDDEN = 16
GRAPH_BATCH = 32
PROFILE_BATCH = 384
ADDED_ACTIVITY = 0.5
MODELS = {
    "pitch-class profile": None,
    "tonal centroid": None,
    "tonnetz": [3, 4, 5],
    "fifths": [5],
    "steps-2-4-5": [2, 4, 5],
    "none": [],
    "complete": [1, 2, 3, 4, 5, 6],
}
CONDITIONS = ("clean", "missing chord tone", "added tone", "romantic")
PAIRS = (
    ("tonnetz", "fifths"),
    ("tonnetz", "none"),
    ("tonnetz", "steps-2-4-5"),
    ("tonal centroid", "pitch-class profile"),
)
CENTROID = torch.tensor(
    [
        tonal_centroid([float(pitch == index) for index in range(PITCH_CLASSES)])
        for pitch in range(PITCH_CLASSES)
    ]
)


def _examples(corpus: Path, pieces: list[str], chord_types: list[str]) -> dict:
    """Node features (activity, bass), chord tones and class indices of every chord."""
    nodes, tones, targets = [], [], []
    for piece in pieces:
        harmonies = load_harmonies(table_path(corpus, "harmonies", piece))
        notes = load_notes(table_path(corpus, "notes", piece))
        for chord in chord_notes(notes, harmonies):
            if chord.harmony.chord_type not in chord_types:
                continue
            bass = [float(pitch == chord.bass) for pitch in range(PITCH_CLASSES)]
            nodes.append(list(zip(chord.activity, bass, strict=True)))
            tones.append(chord.harmony.pitch_classes)
            targets.append(
                chord.harmony.root * len(chord_types) + chord_types.index(chord.harmony.chord_type)
            )
    return {"nodes": torch.tensor(nodes), "tones": tones, "targets": torch.tensor(targets)}


def _features(nodes: torch.Tensor, model: str) -> torch.Tensor:
    if model == "pitch-class profile":
        return nodes.flatten(start_dim=1)
    if model == "tonal centroid":
        activity = nodes[..., 0]
        centroid = activity @ CENTROID / activity.sum(dim=1, keepdim=True).clamp(min=1e-9)
        return torch.cat((centroid, nodes[..., 1]), dim=1)
    return nodes


def _corrupt(data: dict, condition: str, seed: int) -> torch.Tensor:
    """Remove one sounding chord tone other than the bass, or add one non-chord tone."""
    generator = torch.Generator().manual_seed(seed)
    nodes = data["nodes"].clone()
    for index, chord_tones in enumerate(data["tones"]):
        activity, bass = nodes[index, :, 0], nodes[index, :, 1]
        if condition == "missing chord tone":
            options = [pitch for pitch in chord_tones if activity[pitch] > 0 and bass[pitch] == 0]
        else:
            options = [
                pitch
                for pitch in range(PITCH_CLASSES)
                if pitch not in chord_tones and activity[pitch] == 0
            ]
        if options:
            pitch = options[torch.randint(len(options), (1,), generator=generator).item()]
            activity[pitch] = 0.0 if condition == "missing chord tone" else ADDED_ACTIVITY
    return nodes


def _training_set(
    data: dict,
    model: str,
    intervals: list[int] | None,
    type_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if intervals is not None:
        return _features(data["nodes"], model), data["targets"]
    shifted = [data["nodes"].roll(semitones, dims=1) for semitones in range(PITCH_CLASSES)]
    targets = [
        transpose_classes(data["targets"], semitones, type_count)
        for semitones in range(PITCH_CLASSES)
    ]
    return _features(torch.cat(shifted), model), torch.cat(targets)


def _build(
    model: str,
    intervals: list[int] | None,
    type_count: int,
    directional: bool,
    layers: int,
) -> torch.nn.Module:
    if intervals is None:
        size = _features(torch.zeros(1, PITCH_CLASSES, 2), model).shape[1]
        return ProfileClassifier(size, PITCH_CLASSES * type_count)
    if directional:
        return DirectionalGraphRecognizer(type_count, GRAPH_HIDDEN, intervals, layers)
    return GraphRecognizer(type_count, GRAPH_HIDDEN, intervals)


def _train_epoch(
    network, optimizer, inputs: torch.Tensor, targets: torch.Tensor, batch: int
) -> None:
    network.train()
    for rows in torch.randperm(len(targets)).split(batch):
        optimizer.zero_grad()
        functional.cross_entropy(network(inputs[rows]), targets[rows]).backward()
        optimizer.step()


def _fit(
    model: str,
    intervals: list[int] | None,
    seed: int,
    train: dict,
    validation: dict,
    type_count: int,
    epochs: int,
    directional: bool,
    layers: int,
) -> torch.nn.Module:
    torch.manual_seed(seed)
    network = _build(model, intervals, type_count, directional, layers)
    inputs, targets = _training_set(train, model, intervals, type_count)
    check = _features(validation["nodes"], model)
    optimizer = torch.optim.Adam(network.parameters(), lr=LEARNING_RATE)
    batch = GRAPH_BATCH if intervals is not None else PROFILE_BATCH
    best_loss, best = math.inf, None
    for _ in range(epochs):
        _train_epoch(network, optimizer, inputs, targets, batch)
        network.eval()
        with torch.no_grad():
            loss = functional.cross_entropy(network(check), validation["targets"]).item()
        if loss < best_loss:
            best_loss, best = loss, deepcopy(network.state_dict())
    network.load_state_dict(best)
    return network.eval()


def _run_fold(
    train: dict,
    validation: dict,
    fold_seed: int,
    romantic: dict,
    type_count: int,
    epochs: int,
    directional: bool,
    models: dict,
    layers: int,
    seeds: tuple[int, ...],
    checkpoints: Path | None,
) -> dict:
    torch.set_num_threads(1)
    inputs = {
        "clean": validation["nodes"],
        "missing chord tone": _corrupt(validation, "missing chord tone", fold_seed),
        "added tone": _corrupt(validation, "added tone", fold_seed),
        "romantic": romantic["nodes"],
    }
    targets = {condition: validation["targets"] for condition in CONDITIONS[:3]} | {
        "romantic": romantic["targets"]
    }
    results = {}
    for model, intervals in models.items():
        results[model] = {}
        for seed in seeds:
            network = _fit(
                model, intervals, seed, train, validation, type_count, epochs, directional, layers
            )
            if checkpoints is not None:
                path = checkpoints / f"fold-{fold_seed}" / model / f"seed-{seed}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as destination:
                    torch.save(network.state_dict(), destination)
            with torch.no_grad():
                results[model][str(seed)] = {
                    condition: prediction_metrics(
                        network(_features(inputs[condition], model)), targets[condition]
                    )
                    for condition in CONDITIONS
                }
    return results


def _summary(folds: list[dict]) -> dict:
    """Seed means per fold, then means and spreads across folds, with paired differences."""
    means = [
        {
            model: {
                condition: {
                    metric: statistics.mean(seeds[seed][condition][metric] for seed in seeds)
                    for metric in ("accuracy", "log_loss")
                }
                for condition in CONDITIONS
            }
            for model, seeds in fold.items()
        }
        for fold in folds
    ]
    models = {
        model: {
            condition: {
                metric: per_fold([fold[model][condition][metric] for fold in means])
                for metric in ("accuracy", "log_loss")
            }
            for condition in CONDITIONS
        }
        for model in folds[0]
    }
    paired = {
        f"{first} - {second}": {
            condition: per_fold(
                [
                    fold[first][condition]["accuracy"] - fold[second][condition]["accuracy"]
                    for fold in means
                ]
            )
            for condition in CONDITIONS
        }
        for first, second in PAIRS
        if first in folds[0] and second in folds[0]
    }
    return {"models": models, "paired_accuracy_difference": paired}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, default=Path("configs/folds-all-movements.toml"))
    parser.add_argument(
        "--shift-folds",
        type=Path,
        default=Path("configs/folds-romantic.toml"),
        help="Romantic plan; its folds (not its test pieces) form the shift test.",
    )
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/dcml-mozart"))
    parser.add_argument("--output", type=Path, required=True, help="New results directory.")
    parser.add_argument("--jobs", type=int, default=5, help="Folds trained in parallel processes.")
    parser.add_argument(
        "--epochs", type=int, default=EPOCHS, help="Training epochs; 60 in the fixed design."
    )
    parser.add_argument(
        "--directional", action="store_true", help="Give each graph step direction its own weights."
    )
    parser.add_argument(
        "--graphs", type=Path, help="Graph plan; compare only its graphs with six neighbours."
    )
    parser.add_argument("--layers", type=int, default=2, help="Directional graph layers.")
    parser.add_argument(
        "--seeds", default=",".join(map(str, SEEDS)), help="Comma-separated training seeds."
    )
    parser.add_argument(
        "--checkpoints", action="store_true", help="Save each network under the output folder."
    )
    args = parser.parse_args()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        plan, shift = load_fold_plan(args.folds), load_fold_plan(args.shift_folds)
        models = MODELS
        if args.graphs is not None:
            models = {
                name: steps
                for name, steps in load_graph_plan(args.graphs).graphs.items()
                if len(steps) == 3
            }
        types = plan.chord_types
        folds = [_examples(args.corpus, fold, types) for fold in plan.folds]
        romantic = _examples(
            Path(shift.dataset_path), [piece for fold in shift.folds for piece in fold], types
        )
        trains = []
        for number in range(len(folds)):
            others = [fold for index, fold in enumerate(folds) if index != number]
            trains.append(
                {
                    "nodes": torch.cat([fold["nodes"] for fold in others]),
                    "tones": [tones for fold in others for tones in fold["tones"]],
                    "targets": torch.cat([fold["targets"] for fold in others]),
                }
            )
        run_fold = partial(
            _run_fold,
            romantic=romantic,
            type_count=len(types),
            epochs=args.epochs,
            directional=args.directional,
            models=models,
            layers=args.layers,
            seeds=tuple(int(seed) for seed in args.seeds.split(",")),
            checkpoints=args.output if args.checkpoints else None,
        )
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run_fold, trains, folds, range(1, len(folds) + 1)))
        report = {
            "hypotheses": __doc__.split("Hypotheses:")[1].split("Each fold")[0].strip(),
            "directional": args.directional,
            "layers": args.layers,
            "seeds": args.seeds,
            "examples": {
                "folds": [len(fold["targets"]) for fold in folds],
                "romantic": len(romantic["targets"]),
            },
            "folds": results,
            **_summary(results),
        }
        save_json(report, args.output / "summary.json")
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    for model, conditions in report["models"].items():
        cells = "  ".join(
            f"{condition} {100 * values['accuracy']['mean']:5.1f}"
            for condition, values in conditions.items()
        )
        print(f"{model:20} {cells}")
    for pair, conditions in report["paired_accuracy_difference"].items():
        cells = "  ".join(
            f"{condition} {100 * values['mean']:+.2f} ({sum(gap > 0 for gap in values['per_fold'])}/5)"
            for condition, values in conditions.items()
        )
        print(f"{pair:36} {cells}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
