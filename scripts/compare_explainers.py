"""Compare integrated gradients, gradient times input and occlusion.

For each run, the three methods explain the same predictions on the first
validation examples. Agreement is the mean rank correlation between methods
over each example's explained elements. Faithfulness uses the same test as
explain.py: probability lost when the top 20% of elements are silenced
(fidelity_plus) and when only they are kept (fidelity_minus).
"""

import argparse
from itertools import combinations
from pathlib import Path

import torch

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.evaluation.baseline import load_run
from tonnetz_gnn.evaluation.explanations import (
    MIN_RANKED_ELEMENTS,
    SELECTED_FRACTION,
    explained_elements,
    fidelity,
    gradient_times_input,
    integrated_gradients,
    occlusion,
    rank_correlation,
    top_elements,
)

SAMPLE = 1000


def _explainers(model, inputs, lengths, classes) -> dict[str, torch.Tensor]:
    return {
        "integrated_gradients": integrated_gradients(model, inputs, lengths, classes)[0],
        "gradient_times_input": gradient_times_input(model, inputs, lengths, classes),
        "occlusion": occlusion(model, inputs, lengths, classes),
    }


def _run(checkpoint: Path, dataset: Path) -> dict:
    _, model, _, _, _, split = load_run(checkpoint, dataset, "validation")
    inputs, lengths = split.inputs[:SAMPLE], split.lengths[:SAMPLE]
    logits = model.predict_logits(inputs, lengths)
    classes = logits.argmax(dim=1)
    original = logits.softmax(dim=1).gather(1, classes[:, None]).squeeze(1)
    elements = explained_elements(inputs)
    counts = (
        (elements.flatten(start_dim=1).sum(dim=1) * SELECTED_FRACTION).ceil().long().clamp(min=1)
    )
    scores = _explainers(model, inputs, lengths, classes)

    faithfulness = {}
    for name, attribution in scores.items():
        plus, minus = fidelity(
            model, inputs, lengths, classes, original, top_elements(attribution, elements, counts)
        )
        faithfulness[name] = {
            "fidelity_plus": plus.mean().item(),
            "fidelity_minus": minus.mean().item(),
        }
    ranked = [index for index, mask in enumerate(elements) if mask.sum() >= MIN_RANKED_ELEMENTS]
    agreement = {
        f"{first} vs {second}": sum(
            rank_correlation(
                scores[first][index][elements[index]], scores[second][index][elements[index]]
            )
            for index in ranked
        )
        / len(ranked)
        for first, second in combinations(scores, 2)
    }
    return {"faithfulness": faithfulness, "agreement": agreement}


def _mean(results: list[dict], section: str) -> dict:
    keys = results[0][section]
    if section == "agreement":
        return {key: sum(result[section][key] for result in results) / len(results) for key in keys}
    return {
        name: {
            metric: sum(result[section][name][metric] for result in results) / len(results)
            for metric in keys[name]
        }
        for name in keys
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, required=True, help="Folder with fold-N/<model>/seed-N runs."
    )
    parser.add_argument("--models", required=True, help="Comma-separated model folder names.")
    parser.add_argument("--output", type=Path, required=True, help="New JSON file.")
    args = parser.parse_args()
    try:
        summary = {}
        for name in args.models.split(","):
            runs = sorted(args.runs.glob(f"fold-*/{name}/seed-*"))
            if not runs:
                raise ValueError(f"No runs for {name} under {args.runs}")
            results = [
                _run(run / "checkpoint.pt", run.parent.parent / "dataset.json") for run in runs
            ]
            summary[name] = {
                "runs": len(results),
                "faithfulness": _mean(results, "faithfulness"),
                "agreement": _mean(results, "agreement"),
            }
        save_json({"runs": str(args.runs), "sample": SAMPLE, "models": summary}, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    for name, result in summary.items():
        print(name)
        for method, values in result["faithfulness"].items():
            scores = (
                f"fidelity+ {values['fidelity_plus']:.3f}  fidelity- {values['fidelity_minus']:.3f}"
            )
            print(f"   {method:22} {scores}")
        for pair, value in result["agreement"].items():
            print(f"   agreement {pair}: {value:.2f}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
