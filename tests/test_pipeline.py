"""Segmentation, beats and time-weighted accuracy of the chord-analysis pipeline."""

from fractions import Fraction
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from tonnetz_gnn.data.harmonies import Harmony
from tonnetz_gnn.data.notes import Note

# The script imports its sibling scripts, so the scripts folder goes on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pipeline = importlib.import_module("pipeline")


def _chord(onset: int, duration: int, root: int, chord_type: str) -> Harmony:
    return Harmony(Fraction(onset), Fraction(duration), root, chord_type, (), "")


class PipelineTests(unittest.TestCase):
    def test_pipeline_pieces(self):
        onsets = [Fraction(time) for time in range(4)]
        self.assertEqual(pipeline._peaks(onsets, [1, 3, 3, 2], Fraction(1)), [(1, 3)])
        self.assertEqual(len(pipeline._peaks(onsets, [1, 3, 3, 2], Fraction(0))), 4)

        with TemporaryDirectory() as directory:
            measures = Path(directory) / "measures.tsv"
            measures.write_text(
                "quarterbeats\tduration_qb\ttimesig\n0\t1.0\t4/4\n1\t3.0\t6/8\n4\t3.0\t3/4\n",
                encoding="utf-8",
            )
            self.assertEqual(
                pipeline._beats(measures), [0, 1, Fraction(5, 2), 4, 5, 6]
            )

        # C major for two quarter notes, then A minor; the estimate cuts after one.
        harmonies = [_chord(0, 2, 0, "M"), _chord(2, 2, 9, "m"), _chord(4, 1, 7, "Ger")]
        notes = [
            Note(60, Fraction(0), Fraction(2), 1, 1, None, None),
            Note(57, Fraction(2), Fraction(2), 1, 1, None, None),
        ]
        peaks = {"tonal centroid": {Fraction(0): [(Fraction(1), 0.9), (Fraction(3), 0.2)]}}
        scores = {"tonal centroid": [0.9, 0.2]}
        piece = pipeline.Piece(notes, harmonies, [0, 2, 4, 5], [0, 5], peaks, scores)
        estimate = pipeline._boundaries(piece, "tonal centroid", {"distance": 0, "threshold": 0.5})
        self.assertEqual(estimate, [0, 1, 5])
        estimate.insert(2, Fraction(4))
        scores = pipeline._segmentation([piece], [estimate])
        self.assertEqual((scores["over"], scores["under"], scores["score"]), (0.8, 0.8, 0.8))
        oracle = pipeline._segmentation([piece], [piece.reference])
        self.assertEqual((oracle["over"], oracle["under"]), (1.0, 1.0))

        nodes, positions = pipeline._segment_nodes(piece, estimate)
        self.assertEqual(positions, [0, 1])  # the last segment has no notes
        self.assertEqual([row[1] for row in nodes[1]][9], 1.0)  # A is the bass
        # "Ger" is not in the plan, so only four quarter notes count; one is wrong.
        labels = [(0, "M"), (9, "m"), None]
        self.assertEqual(pipeline._correct_time(piece, estimate, labels, ["M", "m"]), (4.0, 3.0))


if __name__ == "__main__":
    unittest.main()
