"""Shared node projections and mean aggregation before a chord-sequence GRU.

The update follows the GraphSAGE mean operator:
https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.SAGEConv.html
"""

import torch
from torch import nn

from tonnetz_gnn.data.tonnetz import PITCH_CLASSES, build_tonnetz
from tonnetz_gnn.models.gru import GRUChordPredictor
from tonnetz_gnn.training.data import CHORD_TYPE_AND_DURATION, ROOTS, TONES

NODE_INPUT_FEATURES = 2


class TonnetzChordPredictor(GRUChordPredictor):
    def __init__(
        self, hidden_size: int, num_classes: int, chord_type_count: int,
        node_hidden_size: int, message_passing: bool,
    ):
        recurrent_input_size = PITCH_CLASSES * node_hidden_size + chord_type_count + 1
        super().__init__(hidden_size, num_classes, recurrent_input_size)
        self.self_projection = nn.Linear(NODE_INPUT_FEATURES, node_hidden_size)
        self.neighbour_projection = nn.Linear(
            NODE_INPUT_FEATURES, node_hidden_size, bias=False,
        )
        aggregation = torch.eye(PITCH_CLASSES)
        if message_passing:
            aggregation = torch.zeros(PITCH_CLASSES, PITCH_CLASSES)
            for pitch, neighbours in build_tonnetz().items():
                aggregation[pitch, list(neighbours)] = 1 / len(neighbours)
        self.register_buffer("aggregation", aggregation)

    def encode_chords(self, inputs: torch.Tensor) -> torch.Tensor:
        nodes = torch.stack((inputs[..., TONES], inputs[..., ROOTS]), dim=-1)
        neighbours = self.aggregation @ nodes
        encoded = (
            self.self_projection(nodes) + self.neighbour_projection(neighbours)
        ).relu()
        # Keep node order: pooling would discard the absolute pitch positions.
        flattened = encoded.flatten(start_dim=-2)
        return torch.cat((flattened, inputs[..., CHORD_TYPE_AND_DURATION]), dim=-1)

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return super().forward(self.encode_chords(inputs), lengths)

    @torch.no_grad()
    def hidden_state(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self._final_state(self.encode_chords(inputs), lengths)
