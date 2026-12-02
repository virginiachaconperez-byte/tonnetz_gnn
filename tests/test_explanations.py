"""Attributions add up to the prediction change and cover sounding tones and implied roots."""

import unittest

import torch

from tonnetz_gnn.data.tonnetz import PITCH_CLASSES
from tonnetz_gnn.evaluation.explanations import (
    _complexity, _top_elements, explained_elements, integrated_gradients, keep_tones,
)
from tonnetz_gnn.models.tonnetz import TonnetzChordPredictor
from tonnetz_gnn.training.data import CHORD_TYPE_AND_DURATION, TONES


class ExplanationTests(unittest.TestCase):
    def test_integrated_gradients(self):
        type_count = 2
        torch.manual_seed(3)
        model = TonnetzChordPredictor(8, PITCH_CLASSES * type_count, type_count, 4, True).eval()
        feature_count = 2 * PITCH_CLASSES + type_count + 1
        inputs = torch.zeros(3, 2, feature_count)
        for c_major_tone in (0, 4, 7):
            inputs[:, :, c_major_tone] = 1
        inputs[:, :, PITCH_CLASSES] = 1
        inputs[:, :, 2 * PITCH_CLASSES] = 1
        inputs[:, :, -1] = 2
        inputs[2, 1] = 0
        inputs[1, 0, 0] = 0
        lengths = torch.tensor([2, 2, 1])
        classes = torch.tensor([0, 5, 9])

        attributions, gap = integrated_gradients(model, inputs, lengths, classes)

        torch.testing.assert_close(attributions.flatten(start_dim=1).sum(dim=1), gap, atol=1e-3, rtol=0)
        silent = ~explained_elements(inputs)
        self.assertTrue(torch.all(attributions[silent] == 0))
        implied_root = (1, 0, 0)
        self.assertFalse(silent[implied_root])
        self.assertNotEqual(attributions[implied_root].item(), 0)
        with self.assertRaisesRegex(ValueError, "chord inputs"):
            integrated_gradients(model, torch.zeros(1, 1, PITCH_CLASSES + 1), lengths[:1], classes[:1])

        scores = torch.tensor([[[0.5, -0.3, 0.2, 0.0]], [[0.0, 0.0, 0.0, 0.0]]])
        sounding = torch.tensor([[[True, True, True, False]], [[True, True, False, False]]])
        self.assertEqual(_complexity(scores, sounding).tolist(), [2, 2])
        top = _top_elements(scores, sounding, torch.tensor([1, 1]))
        self.assertEqual(top[0, 0].tolist(), [True, False, False, False])

        silenced = keep_tones(inputs, torch.zeros_like(inputs[..., TONES]))
        self.assertTrue(torch.all(silenced[..., : 2 * PITCH_CLASSES] == 0))
        torch.testing.assert_close(
            silenced[..., CHORD_TYPE_AND_DURATION], inputs[..., CHORD_TYPE_AND_DURATION],
        )


if __name__ == "__main__":
    unittest.main()
