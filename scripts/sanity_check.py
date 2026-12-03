"""Check that explanations depend on the trained weights (parameter randomisation).

For each checkpoint, integrated gradients for the trained model are compared
with those of copies whose weights are re-initialised: every layer at once,
and each layer alone. Explanations that track what the model learned should
lose most of their agreement. The same predicted classes are explained in
every case, so only the weights change.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import torch

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.evaluation.baseline import load_run
from tonnetz_gnn.evaluation.explanations import (
    MIN_RANKED_ELEMENTS,
    explained_elements,
    integrated_gradients,
    rank_correlation,
)

SAMPLE = 500


def _agreement(first: torch.Tensor, second: torch.Tensor, elements: torch.Tensor) -> float:
    """Mean rank correlation over examples with enough explained elements."""
    correlations = [
        rank_correlation(first[index][mask], second[index][mask])
        for index, mask in enumerate(elements)
        if mask.sum() >= MIN_RANKED_ELEMENTS
    ]
    return sum(correlations) / len(correlations)


def _randomised(model: torch.nn.Module, names: list[str]) -> torch.nn.Module:
    copy = deepcopy(model)
    torch.manual_seed(0)
    for name in names:
        getattr(copy, name).reset_parameters()
    return copy


def _check(checkpoint: Path, dataset: Path) -> dict:
    _, model, config, _, _, split = load_run(checkpoint, dataset, "validation")
    inputs, lengths = split.inputs[:SAMPLE], split.lengths[:SAMPLE]
    classes = model.predict_logits(inputs, lengths).argmax(dim=1)
    elements = explained_elements(inputs)
    trained, _ = integrated_gradients(model, inputs, lengths, classes)
    layers = [
        name for name, module in model.named_children() if hasattr(module, "reset_parameters")
    ]
    variants = {"all layers": layers, **{name: [name] for name in layers}}
    return {
        "model": config.architecture,
        "examples": len(classes),
        "rank_agreement_with_trained": {
            variant: _agreement(
                trained,
                integrated_gradients(_randomised(model, names), inputs, lengths, classes)[0],
                elements,
            )
            for variant, names in variants.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, nargs="+", required=True, help="Run folders with checkpoint.pt."
    )
    parser.add_argument(
        "--dataset", type=Path, required=True, help="Dataset the runs were trained on."
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSON file.")
    args = parser.parse_args()
    try:
        report = {str(run): _check(run / "checkpoint.pt", args.dataset) for run in args.runs}
        save_json({"sample": SAMPLE, "runs": report}, args.output)
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    for run, result in report.items():
        cells = ", ".join(
            f"{name} {value:.2f}" for name, value in result["rank_agreement_with_trained"].items()
        )
        print(f"{run}: {cells}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
