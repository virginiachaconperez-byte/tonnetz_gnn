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
from tonnetz_gnn.models.gru import ChordPredictor
from tonnetz_gnn.training.data import ROOTS, TONES, transpose_classes, transpose_inputs

INTEGRATION_STEPS = 256
SELECTED_FRACTION = 0.2
COVERAGE = 0.8
RANDOM_DRAWS = 5
TRANSPOSITION = 1
MIN_RANKED_ELEMENTS = 3


def _class_log_probability(logits: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
    return logits.log_softmax(dim=1).gather(1, classes[:, None]).squeeze(1)


def _predict(
    model: ChordPredictor, inputs: torch.Tensor, lengths: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Predicted classes and their probabilities."""
    logits = model.predict_logits(inputs, lengths)
    predictions = logits.argmax(dim=1)
    return predictions, _class_log_probability(logits, predictions).exp()


def _log_probability(
    model: ChordPredictor, inputs: torch.Tensor, lengths: torch.Tensor, classes: torch.Tensor,
) -> torch.Tensor:
    return _class_log_probability(model(inputs, lengths), classes)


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
    model: ChordPredictor, inputs: torch.Tensor, lengths: torch.Tensor, classes: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return tone attributions and the log-probability gap they should add up to.

    The baseline keeps chord types and durations and silences all tones.
    """
    if inputs.shape[-1] <= ROOTS.stop:
        raise ValueError("Explanations need chord inputs, whose tones are the explained elements")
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


def gradient_times_input(
    model: ChordPredictor, inputs: torch.Tensor, lengths: torch.Tensor, classes: torch.Tensor,
) -> torch.Tensor:
    """One gradient at the input times its distance from the silent baseline."""
    point = inputs.clone().requires_grad_()
    gradient = torch.autograd.grad(_log_probability(model, point, lengths, classes).sum(), point)[0]
    attributions = inputs * gradient
    return attributions[..., TONES] + attributions[..., ROOTS]


def occlusion(
    model: ChordPredictor, inputs: torch.Tensor, lengths: torch.Tensor, classes: torch.Tensor,
) -> torch.Tensor:
    """Log probability lost when each element alone is silenced, tone and root flag."""
    elements = explained_elements(inputs)
    scores = torch.zeros(elements.shape)
    with torch.no_grad():
        original = _log_probability(model, inputs, lengths, classes)
        for step, pitch in elements.any(dim=0).nonzero().tolist():
            keep = torch.ones_like(elements, dtype=inputs.dtype)
            keep[:, step, pitch] = 0
            silenced = _log_probability(model, keep_tones(inputs, keep), lengths, classes)
            scores[:, step, pitch] = original - silenced
    return scores * elements


def top_elements(scores: torch.Tensor, active: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    flat = scores.masked_fill(~active, -math.inf).flatten(start_dim=1)
    ranks = flat.argsort(dim=1, descending=True).argsort(dim=1)
    return (ranks < counts[:, None]).view_as(active) & active


def fidelity(
    model: ChordPredictor, inputs: torch.Tensor, lengths: torch.Tensor,
    classes: torch.Tensor, original: torch.Tensor, selected: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Probability lost when removing the selected tones, and when keeping only them."""
    with torch.no_grad():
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


def rank_correlation(first: torch.Tensor, second: torch.Tensor) -> float:
    first_ranks = first.argsort().argsort().float()
    second_ranks = second.argsort().argsort().float()
    return torch.corrcoef(torch.stack((first_ranks, second_ranks)))[0, 1].item()


def _stability(
    model: ChordPredictor, inputs: torch.Tensor, lengths: torch.Tensor,
    predictions: torch.Tensor, attributions: torch.Tensor, type_count: int,
) -> tuple[list[float], int]:
    """Rank agreement after transposition, for predictions that transpose with the input."""
    shifted = transpose_inputs(inputs, TRANSPOSITION)
    shifted_classes = transpose_classes(predictions, TRANSPOSITION, type_count)
    shifted_predictions, _ = _predict(model, shifted, lengths)
    consistent = shifted_predictions == shifted_classes
    shifted_attributions, _ = integrated_gradients(model, shifted, lengths, shifted_classes)
    expected = attributions.roll(TRANSPOSITION, dims=-1)
    active = explained_elements(shifted)
    correlations = [
        rank_correlation(expected[index][active[index]], shifted_attributions[index][active[index]])
        for index in consistent.nonzero().flatten().tolist()
        if active[index].sum() >= MIN_RANKED_ELEMENTS
    ]
    if not correlations:
        raise ValueError(
            f"No transposition-consistent prediction has {MIN_RANKED_ELEMENTS} or more elements;"
            " stability is undefined",
        )
    return correlations, int(consistent.sum())


def explain_checkpoint(checkpoint_path: Path, dataset_path: Path) -> dict:
    """Explain validation predictions only; test pieces stay untouched."""
    split_name = "validation"
    _, model, config, _, dataset_hash, split = load_run(checkpoint_path, dataset_path, split_name)
    inputs, lengths = split.inputs, split.lengths

    predictions, original = _predict(model, inputs, lengths)
    attributions, gap = integrated_gradients(model, inputs, lengths, predictions)
    active = explained_elements(inputs)
    active_counts = active.flatten(start_dim=1).sum(dim=1)
    selected_counts = (active_counts * SELECTED_FRACTION).ceil().long().clamp(min=1)

    def fidelity_of(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        selected = top_elements(scores, active, selected_counts)
        return fidelity(model, inputs, lengths, predictions, original, selected)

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
