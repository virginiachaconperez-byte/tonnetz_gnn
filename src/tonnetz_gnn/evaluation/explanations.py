"""Explain predictions by earlier chord tones and measure the explanations.

Each element is one pitch class of one earlier chord whose tone or root flag
is set, scored by both flags together. A root replaced by a non-chord tone,
as in ``I6(2)``, still counts because the model receives its root flag.
Integrated gradients follow Sundararajan et al. (2017); fidelity follows
GraphFramEx; complexity and stability follow the Quantus categories.
"""

import math
from pathlib import Path

import torch

from tonnetz_gnn.evaluation.baseline import load_run
from tonnetz_gnn.models.gru import GRUChordPredictor
from tonnetz_gnn.training.data import ROOTS, TONES, transpose_classes, transpose_inputs

INTEGRATION_STEPS = 256
SELECTED_FRACTION = 0.2
COVERAGE = 0.8
RANDOM_DRAWS = 5
TRANSPOSITION = 1
MIN_RANKED_ELEMENTS = 3


def _log_probability(
    model: GRUChordPredictor, inputs: torch.Tensor, lengths: torch.Tensor, classes: torch.Tensor,
) -> torch.Tensor:
    log_probabilities = model(inputs, lengths).log_softmax(dim=1)
    return log_probabilities.gather(1, classes[:, None]).squeeze(1)


def explained_elements(inputs: torch.Tensor) -> torch.Tensor:
    """Pitch classes that sound or carry the root flag, at each earlier chord."""
    return (inputs[..., TONES] > 0) | (inputs[..., ROOTS] > 0)


def keep_tones(inputs: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """Silence every tone where ``keep`` is false, with its root flag."""
    masked = inputs.clone()
    masked[..., TONES] *= keep
    masked[..., ROOTS] *= keep
    return masked


def integrated_gradients(
    model: GRUChordPredictor, inputs: torch.Tensor, lengths: torch.Tensor, classes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return tone attributions and the log-probability gap they should add up to.

    The baseline keeps chord types and durations and silences all tones.
    """
    baseline = keep_tones(inputs, torch.zeros_like(inputs[..., TONES]))
    gradient_sum = torch.zeros_like(inputs)
    for step in range(INTEGRATION_STEPS):
        alpha = (step + 0.5) / INTEGRATION_STEPS
        point = (baseline + alpha * (inputs - baseline)).requires_grad_()
        output = _log_probability(model, point, lengths, classes).sum()
        gradient_sum += torch.autograd.grad(output, point)[0]
    attributions = (inputs - baseline) * gradient_sum / INTEGRATION_STEPS
    with torch.no_grad():
        gap = (
            _log_probability(model, inputs, lengths, classes)
            - _log_probability(model, baseline, lengths, classes)
        )
    return attributions[..., TONES] + attributions[..., ROOTS], gap


def _top_elements(scores: torch.Tensor, active: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    flat = scores.masked_fill(~active, -math.inf).flatten(start_dim=1)
    ranks = flat.argsort(dim=1, descending=True).argsort(dim=1)
    return (ranks < counts[:, None]).view_as(active) & active


def _fidelity(
    model: GRUChordPredictor, inputs: torch.Tensor, lengths: torch.Tensor,
    classes: torch.Tensor, selected: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Probability lost when removing the selected tones, and when keeping only them."""
    with torch.no_grad():
        original = _log_probability(model, inputs, lengths, classes).exp()
        removed = _log_probability(model, keep_tones(inputs, ~selected), lengths, classes).exp()
        kept = _log_probability(model, keep_tones(inputs, selected), lengths, classes).exp()
    return original - removed, original - kept


def _complexity(attributions: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    """Number of tones whose absolute attributions cover the coverage share."""
    magnitudes = attributions.abs().masked_fill(~active, 0).flatten(start_dim=1)
    ordered = magnitudes.sort(dim=1, descending=True).values
    total = ordered.sum(dim=1, keepdim=True)
    covered = ordered.cumsum(dim=1) >= COVERAGE * total
    counts = covered.float().argmax(dim=1) + 1
    active_counts = active.flatten(start_dim=1).sum(dim=1)
    return torch.where(total.squeeze(1) > 0, counts, active_counts)


def _rank_correlation(first: torch.Tensor, second: torch.Tensor) -> float:
    first_ranks = first.argsort().argsort().float()
    second_ranks = second.argsort().argsort().float()
    return torch.corrcoef(torch.stack((first_ranks, second_ranks)))[0, 1].item()


def _stability(
    model: GRUChordPredictor, inputs: torch.Tensor, lengths: torch.Tensor,
    predictions: torch.Tensor, attributions: torch.Tensor, type_count: int,
) -> tuple[list[float], int]:
    """Rank agreement after transposition, for predictions that transpose with the input."""
    shifted = transpose_inputs(inputs, TRANSPOSITION)
    shifted_classes = transpose_classes(predictions, TRANSPOSITION, type_count)
    with torch.no_grad():
        consistent = model(shifted, lengths).argmax(dim=1) == shifted_classes
    shifted_attributions, _ = integrated_gradients(model, shifted, lengths, shifted_classes)
    expected = attributions.roll(TRANSPOSITION, dims=-1)
    active = explained_elements(shifted)
    correlations = []
    for index in consistent.nonzero().flatten().tolist():
        mask = active[index]
        if mask.sum() < MIN_RANKED_ELEMENTS:
            continue
        correlations.append(
            _rank_correlation(expected[index][mask], shifted_attributions[index][mask]),
        )
    return correlations, int(consistent.sum())


def explain_checkpoint(checkpoint_path: Path, dataset_path: Path) -> dict:
    """Explain validation predictions only; test pieces stay untouched."""
    split_name = "validation"
    _, model, config, _, dataset_hash, split = load_run(checkpoint_path, dataset_path, split_name)
    if config.input_representation != "chords":
        raise ValueError("Explanations need chord inputs, whose tones are the explained elements")
    model.eval()
    inputs, lengths = split.inputs, split.lengths

    with torch.no_grad():
        predictions = model(inputs, lengths).argmax(dim=1)
    attributions, gap = integrated_gradients(model, inputs, lengths, predictions)
    active = explained_elements(inputs)
    active_counts = active.flatten(start_dim=1).sum(dim=1)
    selected_counts = (active_counts * SELECTED_FRACTION).ceil().long().clamp(min=1)

    def fidelity_of(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        selected = _top_elements(scores, active, selected_counts)
        return _fidelity(model, inputs, lengths, predictions, selected)

    necessity, sufficiency = fidelity_of(attributions)
    generator = torch.Generator().manual_seed(0)
    random_draws = [
        fidelity_of(torch.rand(active.shape, generator=generator)) for _ in range(RANDOM_DRAWS)
    ]
    random_necessity = torch.stack([draw[0] for draw in random_draws]).mean(dim=0)
    random_sufficiency = torch.stack([draw[1] for draw in random_draws]).mean(dim=0)

    complexity = _complexity(attributions, active)
    correlations, consistent = _stability(
        model, inputs, lengths, predictions, attributions, len(config.chord_types),
    )
    if not correlations:
        raise ValueError("No prediction transposes with its input; stability is undefined")
    completeness_error = (attributions.flatten(start_dim=1).sum(dim=1) - gap).abs()
    return {
        "model": config.architecture,
        "dataset_sha256": dataset_hash,
        "evaluation_split": split_name,
        f"{split_name}_pieces": config.splits[split_name],
        "examples": len(predictions),
        "settings": {
            "explained_class": "model prediction",
            "explained_output": "log probability",
            "integration_steps": INTEGRATION_STEPS,
            "baseline": "tones and root flags silenced; chord types and durations kept",
            "selected_fraction": SELECTED_FRACTION,
            "random_draws": RANDOM_DRAWS,
            "coverage": COVERAGE,
            "transposition_semitones": TRANSPOSITION,
        },
        "metrics": {
            "fidelity_plus": necessity.mean().item(),
            "fidelity_plus_random": random_necessity.mean().item(),
            "fidelity_minus": sufficiency.mean().item(),
            "fidelity_minus_random": random_sufficiency.mean().item(),
            "complexity_tones": complexity.float().mean().item(),
            "complexity_share": (complexity / active_counts).mean().item(),
            "sounding_tones": active_counts.float().mean().item(),
            "stability_rank_correlation": sum(correlations) / len(correlations),
            "transposition_consistency": consistent / len(predictions),
            "completeness_error": completeness_error.mean().item(),
        },
        "stability_examples": len(correlations),
    }
