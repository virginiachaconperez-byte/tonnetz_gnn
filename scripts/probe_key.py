"""Probe whether a model's hidden state encodes the annotated local key.

A linear classifier learns the key of the last context chord (tonic and mode,
24 classes) from hidden states of the training pieces and is scored on the
validation pieces. References: the same architecture with random weights
(what the architecture alone gives), the last chord's input features (what
the most recent chord alone gives), and always guessing the commonest key.
"""

import argparse
from pathlib import Path

import torch
from torch.nn import functional

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.data.harmonies import load_harmonies
from tonnetz_gnn.data.preparation import table_path
from tonnetz_gnn.evaluation.baseline import load_run
from tonnetz_gnn.models import build_model
from tonnetz_gnn.training.data import encode_split, input_size, load_dataset

PROBE_STEPS = 300
PROBE_RATE = 0.05
MODES = ("major", "minor")


def _keys(dataset: dict, split_name: str, corpus: Path) -> torch.Tensor:
    """Key of the chord just before each target, in encode_split's example order."""
    keys = []
    for piece in dataset["splits"][split_name]:
        harmonies = load_harmonies(table_path(corpus, "harmonies", piece["piece"]))
        for example in piece["examples"]:
            tonic, mode = harmonies[example["target_harmony_index"] - 1].local_key
            keys.append(tonic * len(MODES) + MODES.index(mode))
    return torch.tensor(keys)


def _probe(
    train: torch.Tensor, train_keys: torch.Tensor, test: torch.Tensor, test_keys: torch.Tensor
) -> float:
    """Validation accuracy of a linear classifier on standardised features."""
    mean, scale = train.mean(dim=0), train.std(dim=0).clamp(min=1e-6)
    train, test = (train - mean) / scale, (test - mean) / scale
    torch.manual_seed(0)
    probe = torch.nn.Linear(train.shape[1], 12 * len(MODES))
    optimizer = torch.optim.Adam(probe.parameters(), lr=PROBE_RATE)
    for _ in range(PROBE_STEPS):
        optimizer.zero_grad()
        functional.cross_entropy(probe(train), train_keys).backward()
        optimizer.step()
    with torch.no_grad():
        return (probe(test).argmax(dim=1) == test_keys).float().mean().item()


def _last_chord(split) -> torch.Tensor:
    return split.inputs[torch.arange(len(split.lengths)), split.lengths - 1]


def _run(checkpoint: Path, dataset_path: Path) -> dict:
    _, model, config, classes, _, validation = load_run(checkpoint, dataset_path, "validation")
    dataset, _ = load_dataset(dataset_path, config)
    train = encode_split(dataset, "train", config)
    corpus = Path(config.dataset_path)
    train_keys, test_keys = _keys(dataset, "train", corpus), _keys(dataset, "validation", corpus)
    torch.manual_seed(0)
    untrained = build_model(config, len(classes), input_size(config)).eval()

    def probe(features) -> float:
        return _probe(features(train), train_keys, features(validation), test_keys)

    commonest = train_keys.mode().values
    return {
        "trained": probe(lambda split: model.hidden_state(split.inputs, split.lengths)),
        "random_weights": probe(lambda split: untrained.hidden_state(split.inputs, split.lengths)),
        "last_chord_input": probe(_last_chord),
        "commonest_key": (test_keys == commonest).float().mean().item(),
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
                **{
                    key: sum(result[key] for result in results) / len(results) for key in results[0]
                },
            }
        save_json(
            {"runs": str(args.runs), "probe_steps": PROBE_STEPS, "models": summary}, args.output
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(error_message(error))

    for name, result in summary.items():
        print(
            f"{name:18} key accuracy: trained {100 * result['trained']:.1f}%, random weights "
            f"{100 * result['random_weights']:.1f}%, last chord {100 * result['last_chord_input']:.1f}%, "
            f"commonest key {100 * result['commonest_key']:.1f}%"
        )
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
