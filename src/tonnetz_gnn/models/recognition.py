"""Small chord recognisers that read the notes sounding during one chord."""

import torch
from torch import nn

from tonnetz_gnn.models.equivariant import circulant_mean

NODE_FEATURES = 2  # how long the pitch class sounds, and whether it is the bass
PROFILE_HIDDEN = 64


class ProfileClassifier(nn.Module):
    """One hidden layer over a flat feature vector (pitch-class profile or tonal centroid)."""

    def __init__(self, input_size: int, num_classes: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_size, PROFILE_HIDDEN),
            nn.ReLU(),
            nn.Linear(PROFILE_HIDDEN, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


class GraphRecognizer(nn.Module):
    """Two mean-aggregation layers over a circulant pitch-class graph, then a root readout.

    Every pitch class shares the weights, so transposing the notes shifts the
    predicted root by the same amount. Two layers let information travel two
    steps, which covers a whole triangle of the Tonnetz.
    """

    def __init__(self, type_count: int, hidden_size: int, intervals: list[int]):
        super().__init__()
        self.register_buffer("aggregation", circulant_mean(intervals))
        self.first_self = nn.Linear(NODE_FEATURES, hidden_size)
        self.first_neighbours = nn.Linear(NODE_FEATURES, hidden_size, bias=False)
        self.second_self = nn.Linear(hidden_size, hidden_size)
        self.second_neighbours = nn.Linear(hidden_size, hidden_size, bias=False)
        self.readout = nn.Linear(hidden_size, type_count)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        hidden = (self.first_self(nodes) + self.first_neighbours(self.aggregation @ nodes)).relu()
        hidden = (
            self.second_self(hidden) + self.second_neighbours(self.aggregation @ hidden)
        ).relu()
        # Root-major logits, matching chord_classes: index = root * types + type.
        return self.readout(hidden).flatten(start_dim=1)


class DirectionalGraphRecognizer(nn.Module):
    """Like GraphRecognizer, but each step direction has its own weights.

    A mean over neighbours cannot tell a major third from a minor third, and
    chord quality depends on exactly that. Here the neighbour a given number
    of semitones up has its own weights, still shared by every pitch class, so
    the model stays equivariant to transposition.
    """

    def __init__(self, type_count: int, hidden_size: int, intervals: list[int], layers: int = 2):
        super().__init__()
        self.steps = sorted({step % 12 for interval in intervals for step in (interval, -interval)})
        widths = (NODE_FEATURES, *[hidden_size] * (layers - 1))
        self.self_layers = nn.ModuleList(nn.Linear(width, hidden_size) for width in widths)
        self.step_layers = nn.ModuleList(
            nn.ModuleList(nn.Linear(width, hidden_size, bias=False) for _ in self.steps)
            for width in widths
        )
        self.readout = nn.Linear(hidden_size, type_count)

    def forward(self, nodes: torch.Tensor) -> torch.Tensor:
        hidden = nodes
        for own, by_step in zip(self.self_layers, self.step_layers, strict=True):
            # roll(-step) puts the pitch class `step` semitones up at each position.
            messages = sum(
                (
                    layer(hidden.roll(-step, dims=1))
                    for step, layer in zip(self.steps, by_step, strict=True)
                ),
                start=torch.zeros(()),
            )
            hidden = (own(hidden) + messages).relu()
        return self.readout(hidden).flatten(start_dim=1)
