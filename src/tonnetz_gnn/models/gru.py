"""GRU baseline for a sequence of notes or chords, without graph processing."""

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class ChordPredictor(nn.Module):
    """Any model mapping padded chord sequences and their lengths to class logits."""

    @torch.no_grad()
    def predict_logits(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self(inputs, lengths)


class GRUChordPredictor(ChordPredictor):
    def __init__(self, hidden_size: int, num_classes: int, input_size: int):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, num_classes)

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(inputs, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.output(hidden.squeeze(0))
