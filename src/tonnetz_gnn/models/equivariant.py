"""A transposition-equivariant chord predictor whose notes talk only along a graph.

Every pitch class runs the same small network: it encodes its own tone and
root flags, the mean flags of its graph neighbours, and the chord type and
duration; one shared GRU follows that history; the final states are mixed
once more along the graph; and each pitch class scores itself as the root of
every chord type. All parameters are shared across pitch classes and the graph
is circulant, so transposing the input shifts the logits by the same amount.
Pitch classes exchange information only through the graph, so its choice
decides what the model can combine.
"""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

from tonnetz_gnn.data.tonnetz import PITCH_CLASSES
from tonnetz_gnn.models.gru import ChordPredictor
from tonnetz_gnn.training.data import CHORD_TYPE_AND_DURATION, ROOTS, TONES

NODE_INPUT_FEATURES = 2


def circulant_mean(intervals: list[int]) -> torch.Tensor:
    """Mean over the pitch classes a given number of semitones up or down."""
    aggregation = torch.zeros(PITCH_CLASSES, PITCH_CLASSES)
    steps = {step % PITCH_CLASSES for interval in intervals for step in (interval, -interval)}
    for pitch in range(PITCH_CLASSES):
        for step in steps:
            aggregation[pitch, (pitch + step) % PITCH_CLASSES] = 1 / len(steps)
    return aggregation


class EquivariantChordPredictor(ChordPredictor):
    def __init__(
        self, hidden_size: int, chord_type_count: int, node_hidden_size: int, intervals: list[int],
    ):
        super().__init__()
        self.register_buffer("aggregation", circulant_mean(intervals))
        self.encode_self = nn.Linear(NODE_INPUT_FEATURES, node_hidden_size)
        self.encode_neighbours = nn.Linear(NODE_INPUT_FEATURES, node_hidden_size, bias=False)
        self.encode_chord = nn.Linear(chord_type_count + 1, node_hidden_size, bias=False)
        self.gru = nn.GRU(node_hidden_size, hidden_size, batch_first=True)
        self.mix_self = nn.Linear(hidden_size, hidden_size)
        self.mix_neighbours = nn.Linear(hidden_size, hidden_size, bias=False)
        self.readout = nn.Linear(hidden_size, chord_type_count)

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # Root-major logits, matching chord_classes: index = root * types + type.
        return self.readout(self._mixed_states(inputs, lengths)).flatten(start_dim=1)

    @torch.no_grad()
    def hidden_state(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """The twelve pitch-class states that the readout scores, side by side."""
        return self._mixed_states(inputs, lengths).flatten(start_dim=1)

    def _mixed_states(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = inputs.shape
        nodes = torch.stack((inputs[..., TONES], inputs[..., ROOTS]), dim=-1)
        chord = self.encode_chord(inputs[..., CHORD_TYPE_AND_DURATION]).unsqueeze(-2)
        encoded = (
            self.encode_self(nodes) + self.encode_neighbours(self.aggregation @ nodes) + chord
        ).relu()

        # One sequence per pitch class: (batch * 12, steps, features).
        sequences = encoded.transpose(1, 2).reshape(batch * PITCH_CLASSES, steps, -1)
        packed = pack_padded_sequence(
            sequences, lengths.repeat_interleave(PITCH_CLASSES),
            batch_first=True, enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        states = hidden.squeeze(0).reshape(batch, PITCH_CLASSES, -1)

        return (self.mix_self(states) + self.mix_neighbours(self.aggregation @ states)).relu()
