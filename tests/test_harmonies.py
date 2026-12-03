"""Reference chord import across keys, modes, alterations and phrase markers."""

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tonnetz_gnn.data.harmonies import Harmony, load_harmonies

HEADER = (
    "quarterbeats\tduration_qb\tlabel\tchord\tglobalkey\tlocalkey\troot\tchord_type"
    "\tchord_tones\tadded_tones\n"
)
TRIAD = "0\t1\tI\tI\tC\tI\t0\tM\t0, 4, 1\t\n"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
# C, a, C, e, C, c in C major: relative, relative, leading-tone, leading-tone, parallel.
PLR_SEQUENCE = "".join(
    f"{onset}\t1\t{label}\t{label}\tC\tI\t{root}\t{kind}\t{tones}\t\n"
    for onset, (label, root, kind, tones) in enumerate([
        ("I", 0, "M", "0, 4, 1"), ("vi", 3, "m", "3, 0, 4"), ("I", 0, "M", "0, 4, 1"),
        ("iii", 4, "m", "4, 1, 5"), ("I", 0, "M", "0, 4, 1"), ("i", 0, "m", "0, -3, 1"),
    ])
)


class HarmonyTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.source = Path(self.directory.name) / "harmonies.tsv"

    def test_chord_import(self):
        cases = (
            ("G", "I", "1", "M", "1, 5, 2", "", "V", 2, (2, 6, 9)),
            ("F", "V", "0", "M", "0, 4, 1", "", "I", 0, (0, 4, 7)),
            ("a", "III", "0", "M", "0, 4, 1", "", "I", 0, (0, 4, 7)),
            ("C", "vi/VI", "0", "m", "0, -3, 1", "", "i", 6, (1, 6, 9)),
            ("Bb", "I", "0", "M", "0, 4, 1", "", "I", 10, (2, 5, 10)),
            ("C", "I", "0", "M", "0, 4, 1", "2", "I(9)", 0, (0, 2, 4, 7)),
            ("C", "I", "0", "Mm7", "0, 4, 1, -2", "", "V7/IV", 0, (0, 4, 7, 10)),
        )
        for globalkey, localkey, root, kind, tones, added, label, expected_root, pitches in cases:
            with self.subTest(globalkey=globalkey, localkey=localkey, label=label):
                row = "\t".join(("0", "1", label, label, globalkey, localkey, root, kind, tones, added))
                self.source.write_text(HEADER + row + "\n", encoding="utf-8")
                self.assertEqual(load_harmonies(self.source), [
                    Harmony(Fraction(0), Fraction(1), expected_root, kind, pitches, label),
                ])

        marker = "1\t0\t{\t\tC\tI\t\t\t\t\n"
        second = TRIAD.replace("0\t1\tI\t", "1\t1\tI\t", 1)
        self.source.write_text(HEADER + TRIAD + marker + second, encoding="utf-8")
        self.assertEqual(len(load_harmonies(self.source)), 2)

    def test_invalid_annotations(self):
        cases = {
            "invalid key": TRIAD.replace("\tC\t", "\tH\t"),
            "invalid local key": TRIAD.replace("\tC\tI\t", "\tC\tix\t"),
            "missing root": TRIAD.replace("\t0\tM\t", "\t\tM\t"),
            "invalid tones": TRIAD.replace("0, 4, 1", "0, wrong, 1"),
            "zero chord duration": TRIAD.replace("0\t1\t", "0\t0\t", 1),
            "unrecognised marker": "0\t0\tunknown\t\tC\tI\t\t\t\t\n",
            "phrase markers only": "0\t0\t{\t\tC\tI\t\t\t\t\n",
            "gap": TRIAD + TRIAD.replace("0\t1\t", "2\t1\t", 1),
            "overlap": TRIAD + TRIAD.replace("0\t1\t", "1/2\t1\t", 1),
        }
        for name, rows in cases.items():
            with self.subTest(case=name):
                self.assert_invalid(rows)

    def assert_invalid(self, rows):
        self.source.write_text(HEADER + rows, encoding="utf-8")
        with self.assertRaises(ValueError) as caught:
            load_harmonies(self.source)
        self.assertIn(str(self.source), str(caught.exception))

    def test_tonnetz_moves(self):
        corpus = Path(self.directory.name) / "corpus"
        corpus.mkdir()
        output = Path(self.directory.name) / "moves.json"
        command = [
            sys.executable, str(PROJECT_ROOT / "scripts/tonnetz_moves.py"),
            "--corpus", str(corpus), "--output", str(output),
        ]
        empty = subprocess.run(command, capture_output=True, text=True)
        self.assertNotEqual(empty.returncode, 0)
        self.assertNotIn("Traceback", empty.stderr)

        (corpus / "X-1.harmonies.tsv").write_text(HEADER + PLR_SEQUENCE, encoding="utf-8")
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["plr_moves"], {"P": 1, "R": 2, "L": 2})
        self.assertEqual(set(report["observed"].values()), {1.0})

