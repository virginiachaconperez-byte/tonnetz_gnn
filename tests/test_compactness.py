"""Compactness of the top three pitch classes on the Tonnetz, fifths and chromatic graphs."""

from itertools import combinations
import unittest

import torch

from tonnetz_gnn.evaluation.compactness import (
    GRAPHS, compactness, distance_matrix, top_pitch_classes,
)

C_MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)


class CompactnessTests(unittest.TestCase):
    def test_triads_scales_and_exact_null(self):
        tonnetz, fifths = distance_matrix(GRAPHS["tonnetz"]), distance_matrix(GRAPHS["fifths"])
        self.assertEqual(tonnetz.max().item(), 2)
        self.assertEqual((fifths[0, 7].item(), fifths[0, 6].item()), (1, 6))

        sounding = torch.zeros(1, 12, dtype=torch.bool)
        sounding[0, list(C_MAJOR_SCALE)] = True
        scores = torch.zeros(1, 12)
        scores[0, [0, 4, 7]] = torch.tensor([3.0, 2.0, 1.0])
        scores[0, 1] = 9.0  # C sharp is silent, so it cannot be chosen
        selected = top_pitch_classes(scores, sounding)
        self.assertEqual(selected.tolist(), [[0, 4, 7]])

        c_major = compactness(selected, sounding)
        self.assertEqual(c_major["triad"].item(), 1)
        self.assertEqual(c_major["tonnetz_connected"].item(), 1)
        self.assertEqual(c_major["tonnetz_distance"].item(), 1)
        self.assertLess(c_major["tonnetz_mid_rank"].item(), 0.5)

        # Every choice of three scale tones once: their mean is the null, and the mid-rank averages 0.5.
        triples = torch.tensor(list(combinations(C_MAJOR_SCALE, 3)))
        every = compactness(triples, sounding.expand(len(triples), -1))
        for graph in GRAPHS:
            with self.subTest(graph=graph):
                self.assertAlmostEqual(every[f"{graph}_mid_rank"].mean().item(), 0.5, places=5)
                torch.testing.assert_close(
                    every[f"{graph}_distance"].mean(), every[f"{graph}_distance_null"][0]
                )
        # C major, D minor, E minor, F major, G major and A minor; B diminished is not a triangle.
        self.assertEqual(every["triad"].sum().item(), 6)

        only_c_major = torch.zeros(1, 12, dtype=torch.bool)
        only_c_major[0, [0, 4, 7]] = True
        with self.assertRaisesRegex(ValueError, "more than 3"):
            compactness(selected, only_c_major)


if __name__ == "__main__":
    unittest.main()
