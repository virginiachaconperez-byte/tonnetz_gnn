"""Equivariant graph models that learn which semitone steps to use.

Every pitch class reads the pitch class 1, 2, ..., 11 semitones up through
its own weights, and each of these eleven directions is multiplied by a gate
in [0, 1], shared by all layers. Training adds an L1 penalty on the gates, so
a direction the model does not need closes.

A gate multiplied by free weights could shrink while the weights grow, which
would dodge the penalty without changing the model. So every self and step
weight matrix keeps a fixed size. A matrix can still concentrate its weight
on a few hidden units, so a gate's size is comparable only up to a factor of
at most the square root of the layer width.
"""

import math

import torch
from torch import nn
from torch.nn import functional
from torch.nn.utils.rnn import pack_padded_sequence

from tonnetz_gnn.data.tonnetz import PITCH_CLASSES
from tonnetz_gnn.models.recognition import NODE_FEATURES
from tonnetz_gnn.training.data import CHORD_TYPE_AND_DURATION, ROOTS, TONES

STEPS = tuple(range(1, PITCH_CLASSES))
INITIAL_GATE = 0.5


class FixedNormLinear(nn.Linear):
    """A linear map whose weight matrix always has Frobenius norm sqrt(outputs)."""

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        scale = math.sqrt(self.out_features) / self.weight.norm()
        return functional.linear(inputs, self.weight * scale, self.bias)


class _Gated(nn.Module):
    def __init__(self):
        super().__init__()
        self.gates = nn.Parameter(torch.full((len(STEPS),), INITIAL_GATE))

    def gate_penalty(self) -> torch.Tensor:
        return self.gates.abs().sum()

    @torch.no_grad()
    def clamp_gates(self) -> None:
        self.gates.clamp_(0, 1)

    def _layer(self, own: nn.Module, by_step: nn.ModuleList, nodes: torch.Tensor) -> torch.Tensor:
        """Own term plus gated messages; pitch classes run along dimension -2."""
        messages = sum(
            gate * layer(nodes.roll(-step, dims=-2))  # the pitch class `step` semitones up
            for step, gate, layer in zip(STEPS, self.gates, by_step, strict=True)
        )
        return own(nodes) + messages


def _step_layers(width: int, hidden: int) -> nn.ModuleList:
    return nn.ModuleList(FixedNormLinear(width, hidden, bias=False) for _ in STEPS)


def _own_and_steps(width: int, hidden: int) -> tuple[nn.Module, nn.ModuleList]:
    return FixedNormLinear(width, hidden), _step_layers(width, hidden)


class GatedGraphRecognizer(_Gated):
    """DirectionalGraphRecognizer over all eleven gated directions."""

    def __init__(self, type_count: int, hidden_size: int, layers: int = 2):
        super().__init__()
        widths = (NODE_FEATURES, *[hidden_size] * (layers - 1))
        self.self_layers = nn.ModuleList(FixedNormLinear(width, hidden_size) for width in widths)
        self.step_layers = nn.ModuleList(_step_layers(width, hidden_size) for width in widths)
        self.readout = nn.Linear(hidden_size, type_count)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        hidden = nodes
        for own, by_step in zip(self.self_layers, self.step_layers, strict=True):
            hidden = self._layer(own, by_step, hidden).relu()
        # Root-major logits, matching chord_classes: index = root * types + type.
        return self.readout(hidden).flatten(start_dim=1)


class GatedChordPredictor(_Gated):
    """EquivariantChordPredictor with gated directional steps before and after the GRU."""

    def __init__(self, hidden_size: int, chord_type_count: int, node_hidden_size: int):
        super().__init__()
        self.encode_self, self.encode_steps = _own_and_steps(NODE_FEATURES, node_hidden_size)
        self.encode_chord = nn.Linear(chord_type_count + 1, node_hidden_size, bias=False)
        self.gru = nn.GRU(node_hidden_size, hidden_size, batch_first=True)
        self.mix_self, self.mix_steps = _own_and_steps(hidden_size, hidden_size)
        self.readout = nn.Linear(hidden_size, chord_type_count)

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch, steps, _ = inputs.shape
        nodes = torch.stack((inputs[..., TONES], inputs[..., ROOTS]), dim=-1)
        chord = self.encode_chord(inputs[..., CHORD_TYPE_AND_DURATION]).unsqueeze(-2)
        encoded = (self._layer(self.encode_self, self.encode_steps, nodes) + chord).relu()
        # One sequence per pitch class: (batch * 12, steps, features).
        sequences = encoded.transpose(1, 2).reshape(batch * PITCH_CLASSES, steps, -1)
        packed = pack_padded_sequence(
            sequences, lengths.repeat_interleave(PITCH_CLASSES),
            batch_first=True, enforce_sorted=False,
        )
        _, hidden = self.gru(packed)
        states = hidden.squeeze(0).reshape(batch, PITCH_CLASSES, -1)
        mixed = self._layer(self.mix_self, self.mix_steps, states).relu()
        return self.readout(mixed).flatten(start_dim=1)
