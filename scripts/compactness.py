"""Measure whether the pitch classes an explanation ranks highest lie close together.

Fixed before the first run. Question: do the three pitch classes that an
explanation marks as most important lie close together on the Tonnetz, as a
triangle (a major or minor triad) or touching triangles?

Explanations (post-hoc): integrated gradients of the predicted chord's log
probability, 256 steps. Next-chord models use the project's attributions
(tone and root flag of every earlier chord); a pitch class scores the sum of
its attributions over the earlier chords. Recognition models are explained
from a baseline with no notes sounding; a pitch class scores the sum over its
two inputs, activity and bass. Only validation examples are explained.

Measure: the top three sounding pitch classes by score, on three graphs:
Tonnetz (steps 3, 4, 5), circle of fifths (5) and chromatic scale (1). For
each graph, their mean pairwise shortest-path distance and whether they form
a connected subgraph; on the Tonnetz also whether they form a major or minor
triad. Null: three pitch classes chosen at random from the example's sounding
ones, computed exactly over every such choice instead of by random draws.
The primary measure is the mid-rank of the top three among those choices by
mean distance (strictly closer plus half the ties); the null gives 0.5, lower
is more compact, and it is comparable between graphs of different sizes.
Examples with three or fewer sounding pitch classes have no choice and are
left out. Reference, not a hypothesis: the three pitch classes that sound in
most earlier chords (next chord) or longest (recognition), ties broken with
seed 0, show how compact frequent notes are without any explanation.

Hypotheses, per model, with one value per fold (mean of its seeds):
  H2a the top three are more Tonnetz-compact than random sounding pitch
      classes: Tonnetz mid-rank below 0.5 in at least 4 of 5 folds;
  H2b the top three are more compact on the Tonnetz than on the circle of
      fifths and than on the chromatic scale: Tonnetz mid-rank below each of
      the other two in at least 4 of 5 folds.
Model comparisons (--pairs) are exploratory: per-fold differences of the
mid-ranks, with no predicted direction.
Runs: next chord, every fold and seed of chord-transposed, tonnetz-gru and
node-gru under outputs-main/cross-validation-all-movements and of the 13
equivariant graphs under outputs-main/graphs-all-movements; recognition, seed
1 of every model of recognition.py --directional (two layers), retrained with
--checkpoints because the earlier runs kept no weights.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import statistics

import torch

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import load_fold_plan
from tonnetz_gnn.evaluation.baseline import load_run
from tonnetz_gnn.evaluation.compactness import GRAPHS, TOP, compactness, top_pitch_classes
from tonnetz_gnn.evaluation.explanations import (
    INTEGRATION_STEPS,
    _class_log_probability,
    explained_elements,
    integrated_gradients,
)
from tonnetz_gnn.evaluation.summary import FOLD_STD, per_fold
import recognition

SUPPORTING_FOLDS = 4
TIE_BREAK = 1e-6
SOURCES = ("explanation", "frequency")


def _next_chord(run: Path) -> tuple[torch.Tensor, ...]:
    """Pitch-class scores, sounding pitch classes, how many earlier chords each sounds in,
    and the mean completeness error of the attributions."""
    _, model, _, _, _, split = load_run(
        run / "checkpoint.pt", run.parent.parent / "dataset.json", "validation"
    )
    predictions = model.predict_logits(split.inputs, split.lengths).argmax(dim=1)
    attributions, gap = integrated_gradients(model, split.inputs, split.lengths, predictions)
    elements = explained_elements(split.inputs)
    error = (attributions.flatten(start_dim=1).sum(dim=1) - gap).abs().mean()
    return attributions.sum(dim=1), elements.any(dim=1), elements.sum(dim=1).float(), error


def _recognition(run: Path, data: tuple[list[dict], int]) -> tuple[torch.Tensor, ...]:
    """The same for a chord recogniser, whose inputs are the notes sounding during one chord."""
    folds, type_count = data
    settings = json.loads((run.parents[2] / "summary.json").read_text(encoding="utf-8"))
    name, fold = run.parent.name, int(run.parents[1].name.removeprefix("fold-"))
    nodes = folds[fold - 1]["nodes"]
    network = recognition._build(
        name, recognition.MODELS[name], type_count, settings["directional"], settings["layers"]
    )
    network.load_state_dict(torch.load(run, map_location="cpu", weights_only=True))
    network.eval()

    def log_probability(inputs: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
        return _class_log_probability(network(recognition._features(inputs, name)), classes)

    with torch.no_grad():
        predictions = network(recognition._features(nodes, name)).argmax(dim=1)
    # explanations.integrated_gradients expects chord sequences; these inputs are one chord's notes.
    gradients = torch.zeros_like(nodes)
    for step in range(INTEGRATION_STEPS):
        point = (nodes * (step + 0.5) / INTEGRATION_STEPS).requires_grad_()
        gradients += torch.autograd.grad(log_probability(point, predictions).sum(), point)[0]
    attributions = (nodes * gradients / INTEGRATION_STEPS).sum(dim=2)
    with torch.no_grad():
        gap = log_probability(nodes, predictions) - log_probability(torch.zeros_like(nodes), predictions)
    error = (attributions.sum(dim=1) - gap).abs().mean()
    activity = nodes[..., 0]
    return attributions, activity > 0, activity, error


def _measure(run: Path, explain) -> dict:
    torch.set_num_threads(1)
    scores, sounding, frequency, error = explain(run)
    kept = sounding.sum(dim=1) > TOP
    scores, sounding, frequency = scores[kept], sounding[kept], frequency[kept]
    noise = torch.rand(frequency.shape, generator=torch.Generator().manual_seed(0))
    sources = {
        "explanation": compactness(top_pitch_classes(scores, sounding), sounding),
        "frequency": compactness(top_pitch_classes(frequency + TIE_BREAK * noise, sounding), sounding),
    }
    print(f"== {run}", flush=True)
    return {
        "examples": len(kept),
        "explained_examples": int(kept.sum()),
        "completeness_error": error.item(),
        **{
            source: {measure: values.mean().item() for measure, values in measures.items()}
            for source, measures in sources.items()
        },
    }


def _checks(fold_values: dict[str, list[float]]) -> dict:
    """Fold counts for H2a and H2b from per-fold explanation mid-ranks."""
    tonnetz = fold_values["tonnetz_mid_rank"]
    below_null = sum(value < 0.5 for value in tonnetz)
    below = {}
    for other in GRAPHS:
        if other != "tonnetz":
            pairs = zip(tonnetz, fold_values[f"{other}_mid_rank"], strict=True)
            below[other] = sum(first < second for first, second in pairs)
    return {
        "H2a": {"folds_below_null": below_null, "supported": below_null >= SUPPORTING_FOLDS},
        "H2b": {
            "folds_below": below,
            "supported": all(count >= SUPPORTING_FOLDS for count in below.values()),
        },
    }


def _seed_mean(checkpoints: dict[str, dict], prefix: str, source: str, measure: str) -> float:
    values = [result[source][measure] for key, result in checkpoints.items() if key.startswith(prefix)]
    return statistics.mean(values)


def _fold_means(checkpoints: dict[str, dict], folds: list[str], model: str, source: str) -> dict:
    """One seed mean per fold for every measure of one model and source."""
    measures = next(iter(checkpoints.values()))[source]
    return {
        measure: [_seed_mean(checkpoints, f"{fold}/{model}/", source, measure) for fold in folds]
        for measure in measures
    }


def _difference(first: list[float], second: list[float]) -> dict:
    return per_fold([one - other for one, other in zip(first, second, strict=True)])


def _summary(checkpoints: dict[str, dict], models: list[str], pairs: list[tuple[str, str]]) -> dict:
    """Seed means per fold, then per-fold values, means and spreads for every model."""
    folds = sorted(
        {key.split("/")[0] for key in checkpoints}, key=lambda fold: int(fold.removeprefix("fold-"))
    )
    fold_means = {
        model: {source: _fold_means(checkpoints, folds, model, source) for source in SOURCES}
        for model in models
    }
    summaries = {}
    for model, sources in fold_means.items():
        summaries[model] = {
            source: {measure: per_fold(values) for measure, values in measures.items()}
            for source, measures in sources.items()
        }
        summaries[model]["hypotheses"] = _checks(sources["explanation"])
    comparisons = {}
    for first, second in pairs:
        one, other = fold_means[first]["explanation"], fold_means[second]["explanation"]
        comparisons[f"{first} - {second}"] = {
            f"{graph}_mid_rank": _difference(one[f"{graph}_mid_rank"], other[f"{graph}_mid_rank"])
            for graph in GRAPHS
        }
    return {"models": summaries, "comparisons": comparisons}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("next-chord", "recognition"), required=True)
    parser.add_argument("--runs", type=Path, required=True, help="Folder with fold-N/<model>/ runs.")
    parser.add_argument("--models", required=True, help="Comma-separated model folder names.")
    parser.add_argument("--pairs", default="", help="Comma-separated first:second model pairs.")
    parser.add_argument("--folds", type=Path, default=Path("configs/folds-all-movements.toml"))
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/dcml-mozart"))
    parser.add_argument("--jobs", type=int, default=4, help="Checkpoints explained in parallel.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file.")
    args = parser.parse_args()

    try:
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}")
        models = args.models.split(",")
        pairs = [tuple(pair.split(":")) for pair in args.pairs.split(",") if pair]
        if any(name not in models for pair in pairs for name in pair):
            raise ValueError("Every model in --pairs must also be in --models")
        pattern = "seed-*/" if args.task == "next-chord" else "seed-*.pt"
        runs = {
            model: sorted(args.runs.glob(f"fold-*/{model}/{pattern}")) for model in models
        }
        missing = [model for model, found in runs.items() if not found]
        if missing:
            raise ValueError(f"No runs under {args.runs} for: {', '.join(missing)}")
        explain = _next_chord
        if args.task == "recognition":
            plan = load_fold_plan(args.folds)
            folds = [recognition._examples(args.corpus, fold, plan.chord_types) for fold in plan.folds]
            explain = partial(_recognition, data=(folds, len(plan.chord_types)))
        paths = [run for found in runs.values() for run in found]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(partial(_measure, explain=explain), paths))
        checkpoints = {
            str(path.relative_to(args.runs)).removesuffix(".pt"): result
            for path, result in zip(paths, results, strict=True)
        }
        report = {
            "settings": __doc__.split("Hypotheses,")[0].strip(),
            "hypotheses": "Hypotheses," + __doc__.split("Hypotheses,")[1].split("Runs:")[0].rstrip(),
            "task": args.task,
            "runs": str(args.runs),
            "graphs": GRAPHS,
            "std": FOLD_STD,
            "checkpoints": checkpoints,
            **_summary(checkpoints, models, pairs),
        }
        save_json(report, args.output)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        parser.error(error_message(error))

    for model, sources in report["models"].items():
        cells = "  ".join(
            f"{graph} {sources['explanation'][f'{graph}_mid_rank']['mean']:.3f}" for graph in GRAPHS
        )
        checks = sources["hypotheses"]
        print(
            f"{model:22} mid-rank {cells}  H2a {checks['H2a']['supported']}"
            f"  H2b {checks['H2b']['supported']}"
        )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
