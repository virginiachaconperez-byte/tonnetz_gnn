"""Node communication, pitch positions and padding in the graph predictor."""

import unittest

import torch

from tonnetz_gnn.data.tonnetz import PITCH_CLASSES
from tonnetz_gnn.models.tonnetz import TonnetzChordPredictor


class GraphPredictorTests(unittest.TestCase):
    def test_graph_predictor(self):
        node_width = 4
        type_count = 2
        class_count = PITCH_CLASSES * type_count
        torch.manual_seed(7)
        graph = TonnetzChordPredictor(8, class_count, type_count, node_width, True)
        torch.manual_seed(7)
        independent = TonnetzChordPredictor(8, class_count, type_count, node_width, False)
        for connected, isolated in zip(graph.parameters(), independent.parameters(), strict=True):
            torch.testing.assert_close(connected, isolated)
        self.assertFalse(torch.equal(graph.aggregation, independent.aggregation))

        for model in (graph, independent):
            with torch.no_grad():
                model.self_projection.weight.zero_()
                model.self_projection.bias.zero_()
                model.neighbour_projection.weight.fill_(1)

        feature_count = 2 * PITCH_CLASSES + type_count + 1
        duration_column = feature_count - 1
        inputs = torch.zeros(2, 2, feature_count)
        c_pitch, d_pitch, e_pitch = 0, 2, 4
        inputs[..., c_pitch] = 1
        inputs[..., PITCH_CLASSES + c_pitch] = 1
        inputs[..., duration_column] = 1
        inputs.requires_grad_()
        node_channels = slice(0, PITCH_CLASSES * node_width)
        connected = graph.encode_chords(inputs)[..., node_channels].unflatten(
            -1, (PITCH_CLASSES, node_width),
        )
        isolated = independent.encode_chords(inputs)[..., node_channels].unflatten(
            -1, (PITCH_CLASSES, node_width),
        )
        self.assertTrue((connected[..., e_pitch, :] > 0).all().item())
        self.assertTrue((connected[..., d_pitch, :] == 0).all().item())
        self.assertTrue((isolated[..., e_pitch, :] == 0).all().item())
        connected[..., e_pitch, :].sum().backward()
        self.assertTrue((inputs.grad[..., c_pitch] > 0).all().item())

        shifted = inputs.detach().clone()
        tone_channels = slice(0, PITCH_CLASSES)
        root_channels = slice(PITCH_CLASSES, 2 * PITCH_CLASSES)
        shifted[..., tone_channels] = shifted[..., tone_channels].roll(1, dims=-1)
        shifted[..., root_channels] = shifted[..., root_channels].roll(1, dims=-1)
        encoded = graph.encode_chords(shifted)[..., node_channels].unflatten(
            -1, (PITCH_CLASSES, node_width),
        )
        torch.testing.assert_close(encoded, connected.detach().roll(1, dims=-2))
        self.assertFalse(torch.equal(graph.encode_chords(inputs), graph.encode_chords(shifted)))

        lengths = torch.tensor([1, 2])
        logits = graph.predict_logits(inputs.detach(), lengths)
        self.assertEqual(logits.shape, (2, class_count))
        changed_padding = inputs.detach().clone()
        short_sequence = lengths.argmin().item()
        padding_step = lengths[short_sequence].item()
        changed_padding[short_sequence, padding_step:] = 100
        padded_logits = graph.predict_logits(changed_padding, lengths)
        torch.testing.assert_close(logits, padded_logits)
