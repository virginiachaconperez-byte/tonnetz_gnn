"""Checks for the ambiguity scores and the AUC used to predict analyst disagreement."""

import unittest

import numpy

from tonnetz_gnn.evaluation.disagreement import auc, template_ambiguity, tonnetz_ambiguity


def profile(*pitches: int) -> list[float]:
    return [float(pitch in pitches) for pitch in range(12)]


class DisagreementTests(unittest.TestCase):
    def test_scores_and_auc(self):
        for score in (tonnetz_ambiguity, template_ambiguity):
            with self.subTest(score=score.__name__):
                # A full C major triad is clearer than the bare fifth C-G (C major or minor).
                self.assertLess(score(profile(0, 4, 7)), score(profile(0, 7)))
                self.assertEqual(score(profile(0, 7)), 0.0)
                self.assertAlmostEqual(score(profile(0, 4, 7, 9)), score(profile(2, 6, 9, 11)))
        # C-E-G-A (C6 or Am7) is closer to a tie than C-E-G.
        self.assertGreater(tonnetz_ambiguity(profile(0, 4, 7, 9)), tonnetz_ambiguity(profile(0, 4, 7)))
        labels = numpy.array([False, True, False, True])
        self.assertEqual(auc(numpy.array([0.1, 0.9, 0.2, 0.8]), labels), 1.0)
        self.assertEqual(auc(numpy.array([0.5, 0.5, 0.5, 0.5]), labels), 0.5)
        self.assertEqual(auc(numpy.array([0.1, 0.5, 0.5, 0.9]), labels), 0.875)
        with self.assertRaises(ValueError):
            auc(numpy.array([0.1, 0.2]), numpy.array([False, False]))
