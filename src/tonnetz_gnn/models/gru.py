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

    def _final_state(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        packed = pack_padded_sequence(inputs, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return hidden.squeeze(0)

    def forward(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        return self.output(self._final_state(inputs, lengths))

    @torch.no_grad()
    def hidden_state(self, inputs: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """The GRU state that the output layer reads."""
        return self._final_state(inputs, lengths)
