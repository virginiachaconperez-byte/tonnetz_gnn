"""Build next-chord examples from notes or chords strictly before the target."""

from dataclasses import dataclass, replace
from fractions import Fraction

from tonnetz_gnn.data.harmonies import Harmony
from tonnetz_gnn.data.states import TonnetzState


def _identity(harmony: Harmony) -> tuple:
    """Annotations that differ only in inversion or label share this identity."""
    return harmony.root, harmony.chord_type, harmony.pitch_classes


@dataclass(frozen=True)
class PredictionExample:
    query_time: Fraction
    context: tuple[TonnetzState, ...] | tuple[Harmony, ...]
    target_harmony_index: int


def build_examples(
    states: list[TonnetzState], harmonies: list[Harmony], context_length: int,
) -> list[PredictionExample]:
    """Predict before reference chord changes; ignore inversion-only label changes."""
    if context_length < 1:
        raise ValueError("Context length must be positive")
    examples = []
    previous_chord = None
    for target_index, harmony in enumerate(harmonies):
        chord = _identity(harmony)
        if chord == previous_chord:
            continue
        previous_chord = chord
        earlier = [state for state in states if state.onset < harmony.onset]
        if not earlier:
            continue
        context = tuple(
            TonnetzState(
                state.onset,
                min(state.onset + state.duration, harmony.onset) - state.onset,
                state.node_features,
            )
            for state in earlier[-context_length:]
        )
        examples.append(PredictionExample(harmony.onset, context, target_index))
    return examples


def build_chord_examples(
    harmonies: list[Harmony], context_length: int,
) -> list[PredictionExample]:
    """Use completed earlier chords; merge identical consecutive annotations."""
    if context_length < 1:
        raise ValueError("Context length must be positive")
    history = []
    examples = []
    for target_index, harmony in enumerate(harmonies):
        if history:
            previous = history[-1]
            if _identity(harmony) == _identity(previous):
                history[-1] = replace(
                    previous, duration=previous.duration + harmony.duration,
                )
                continue
            examples.append(PredictionExample(
                harmony.onset, tuple(history[-context_length:]), target_index,
            ))
        history.append(harmony)
    return examples
