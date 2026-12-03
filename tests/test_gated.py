"""Transposition equivariance and closed gates in the learned-step models."""

import unittest

import torch

from tonnetz_gnn.data.tonnetz import PITCH_CLASSES
from tonnetz_gnn.models.gated import GatedChordPredictor, GatedGraphRecognizer
from tonnetz_gnn.training.data import transpose_classes, transpose_inputs


class GatedModelTests(unittest.TestCase):
    def test_equivariance_and_closed_gates(self):
        type_count = 3
        torch.manual_seed(5)
        predictor = GatedChordPredictor(8, type_count, 4).eval()
        recognizer = GatedGraphRecognizer(type_count, 6).eval()
        with torch.no_grad():
            for model in (predictor, recognizer):
                model.gates.uniform_(0.2, 1)  # unequal gates, so a wrong roll would show
        inputs = torch.rand(4, 5, 2 * PITCH_CLASSES + type_count + 1).round()
        lengths = torch.tensor([5, 3, 1, 4])
        nodes = torch.rand(4, PITCH_CLASSES, 2)
        classes = torch.arange(PITCH_CLASSES * type_count).expand(4, -1)
        for semitones in (1, 5):
            moved = transpose_classes(classes, semitones, type_count)
            with torch.no_grad():
                logits = predictor(inputs, lengths)
                shifted = predictor(transpose_inputs(inputs, semitones), lengths)
                torch.testing.assert_close(shifted.gather(1, moved), logits)
                logits = recognizer(nodes)
                shifted = recognizer(nodes.roll(semitones, dims=1))
                torch.testing.assert_close(shifted.gather(1, moved), logits)

        # With every gate shut, a pitch class sees only itself.
        with torch.no_grad():
            recognizer.gates.zero_()
            changed = nodes.clone()
            changed[:, 3] += 1
            before = recognizer(nodes).unflatten(1, (PITCH_CLASSES, type_count))
            after = recognizer(changed).unflatten(1, (PITCH_CLASSES, type_count))
        others = [pitch for pitch in range(PITCH_CLASSES) if pitch != 3]
        torch.testing.assert_close(after[:, others], before[:, others])
        self.assertFalse(torch.equal(after[:, 3], before[:, 3]))

        recognizer.gates.data.fill_(-1)
        recognizer.clamp_gates()
        self.assertEqual(recognizer.gate_penalty().item(), 0)


if __name__ == "__main__":
    unittest.main()
