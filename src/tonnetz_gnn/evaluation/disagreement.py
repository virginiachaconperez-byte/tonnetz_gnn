"""Ambiguity scores for a pitch-class profile, and the AUC of a score for a binary label."""

import math

import numpy

from tonnetz_gnn.data.tonnetz import PITCH_CLASSES, _moves_from, build_tonnetz

TRIADS = [
    frozenset((root + interval) % PITCH_CLASSES for interval in (0, third, 7))
    for root in range(PITCH_CLASSES)
    for third in (4, 3)
]
_STEPS = {pitch: _moves_from(build_tonnetz(), pitch) for pitch in range(PITCH_CLASSES)}


def _margin(fits: list[float]) -> float:
    """Gap between the best and second-best fit; small gaps mean ambiguity."""
    best, second = sorted(fits, reverse=True)[:2]
    return best - second


def tonnetz_ambiguity(profile: list[float]) -> float:
    """Negative margin between the two triads nearest the sounding notes on the Tonnetz.

    A triad's distance is the profile-weighted mean number of Tonnetz steps from
    each sounding pitch class to the triad's nearest tone.
    """
    total = sum(profile)
    distances = [
        sum(weight * min(_STEPS[pitch][tone] for tone in triad) for pitch, weight in enumerate(profile))
        / total
        for triad in TRIADS
    ]
    return -_margin([-distance for distance in distances])


def template_ambiguity(profile: list[float]) -> float:
    """Negative margin between the two triad templates with the highest cosine similarity."""
    norm = math.sqrt(sum(weight * weight for weight in profile))
    fits = [sum(profile[pitch] for pitch in triad) / (norm * math.sqrt(3)) for triad in TRIADS]
    return -_margin(fits)


def auc(scores: numpy.ndarray, labels: numpy.ndarray) -> float:
    """Chance that a positive outranks a negative, ties counting half (Mann-Whitney)."""
    labels = numpy.asarray(labels, dtype=bool)
    if labels.all() or not labels.any():
        raise ValueError("AUC needs both positive and negative labels")
    _, inverse, counts = numpy.unique(scores, return_inverse=True, return_counts=True)
    ranks = (numpy.cumsum(counts) - (counts - 1) / 2)[inverse]
    positives = int(labels.sum())
    negatives = len(labels) - positives
    return float((ranks[labels].sum() - positives * (positives + 1) / 2) / (positives * negatives))
