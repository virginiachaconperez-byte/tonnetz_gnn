"""Measure fidelity with a model fine-tuned on randomly silenced inputs.

Silencing tones creates inputs the model never saw, so the plain fidelity
test partly measures its reaction to unusual chords. Following the idea of
F-Fidelity (Zheng et al., ICLR 2025), a copy of each model is fine-tuned once,
independently of any explainer, on training inputs whose tones are silenced
at random. The original model's integrated-gradients explanations are then
scored with that copy. This is a simplified version: masks at evaluation are
the explanation's top 20% of elements, not random subsets of them.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import torch
from torch.nn import functional

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.evaluation.baseline import load_run
from tonnetz_gnn.evaluation.explanations import (
    SELECTED_FRACTION,
    explained_elements,
    fidelity,
    integrated_gradients,
    keep_tones,
    top_elements,
)
from tonnetz_gnn.training.data import augment_transpositions, encode_split, load_dataset

FINE_TUNE_EPOCHS = 2
RATE_FACTOR = 0.1
MAX_SILENCED = 0.5
SAMPLE = 1000
RANDOM_DRAWS = 5


def _random_silencing(inputs: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Silence each element with a per-example probability drawn from [0, MAX_SILENCED]."""
    rates = torch.rand(len(inputs), 1, 1, generator=generator) * MAX_SILENCED
    silenced = torch.rand(inputs.shape[:2] + (12,), generator=generator) < rates
    return keep_tones(inputs, (~silenced).to(inputs.dtype))


def _fine_tune(model, config, dataset: dict) -> torch.nn.Module:
    copy = deepcopy(model)
    train = encode_split(dataset, "train", config)
    if config.transpose_training:
        train = augment_transpositions(train, config)
    generator = torch.Generator().manual_seed(config.seed)
    optimizer = torch.optim.Adam(copy.parameters(), lr=config.learning_rate * RATE_FACTOR)
    copy.train()
    for _ in range(FINE_TUNE_EPOCHS):
        for batch in torch.randperm(len(train.targets), generator=generator).split(
            config.batch_size
        ):
            optimizer.zero_grad()
            masked = _random_silencing(train.inputs[batch], generator)
            functional.cross_entropy(
                copy(masked, train.lengths[batch]), train.targets[batch]
            ).backward()
            optimizer.step()
    return copy.eval()


def _scores(model, inputs, lengths, classes, selections: dict) -> dict[str, dict[str, float]]:
    with torch.no_grad():
        original = model(inputs, lengths).softmax(dim=1).gather(1, classes[:, None]).squeeze(1)
    results = {}
    for name, selected in selections.items():
        draws = [fidelity(model, inputs, lengths, classes, original, mask) for mask in selected]
        results[name] = {
            "fidelity_plus": sum(plus.mean().item() for plus, _ in draws) / len(draws),
            "fidelity_minus": sum(minus.mean().item() for _, minus in draws) / len(draws),
        }
    return results


def _run(checkpoint: Path, dataset_path: Path) -> dict:
    _, model, config, _, _, split = load_run(checkpoint, dataset_path, "validation")
    dataset, _ = load_dataset(dataset_path, config)
    inputs, lengths = split.inputs[:SAMPLE], split.lengths[:SAMPLE]
    classes = model.predict_logits(inputs, lengths).argmax(dim=1)
    attributions, _ = integrated_gradients(model, inputs, lengths, classes)
    elements = explained_elements(inputs)
    counts = (
        (elements.flatten(start_dim=1).sum(dim=1) * SELECTED_FRACTION).ceil().long().clamp(min=1)
    )
    generator = torch.Generator().manual_seed(0)
    selections = {
        "integrated_gradients": [top_elements(attributions, elements, counts)],
        "random": [
            top_elements(torch.rand(elements.shape, generator=generator), elements, counts)
            for _ in range(RANDOM_DRAWS)
        ],
    }
    tuned = _fine_tune(model, config, dataset)
    return {
        "standard": _scores(model, inputs, lengths, classes, selections),
        "fine_tuned": _scores(tuned, inputs, lengths, classes, selections),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, nargs="+", required=True, help="Run folders with checkpoint.pt."
    )
    parser.add_argument("--output", type=Path, required=True, help="New JSON file.")
    args = parser.parse_args()
    try:
        results = {
            str(run): _run(run / "checkpoint.pt", run.parent.parent / "dataset.json")
            for run in args.runs
        }
        save_json(
            {"fine_tune_epochs": FINE_TUNE_EPOCHS, "sample": SAMPLE, "runs": results}, args.output
        )
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    for run, result in results.items():
        cells = []
        for setting, scores in result.items():
            for name, values in scores.items():
                cells.append(
                    f"{setting}/{name} +{values['fidelity_plus']:.3f} -{values['fidelity_minus']:.3f}"
                )
        print(f"{run}: " + "; ".join(cells))
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
