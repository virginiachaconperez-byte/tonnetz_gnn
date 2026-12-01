"""Preparation workflows for overlaps, ties, rests and zero-duration notes."""

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest

from tonnetz_gnn.data.notes import Note
from tonnetz_gnn.data.states import TonnetzState, build_states

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = 'dataset_path = "corpus"\npiece = "example"\nseed = 42\ncontext_length = 8\n'
NOTES = (
    "midi\tquarterbeats\tduration_qb\tstaff\tvoice\tgracenote\ttied\n"
    "60\t1\t0.25\t1\t1\t\t-1\n"
    "60\t0\t1\t1\t1\t\t1\n"
    "72\t1/4\t1.25\t2\t1\t\t\n"
    "62\t1/3\t0\t1\t1\tgrace16\t\n"
    "64\t2\t1\t1\t1\t\t\n"
    "65\t3\t0\t1\t1\tgrace16\t\n"
)
HARMONIES = (
    "quarterbeats\tduration_qb\tlabel\tchord\tglobalkey\tlocalkey\troot\tchord_type"
    "\tchord_tones\tadded_tones\n"
    "0\t1\tI\tI\tC\tI\t0\tM\t0, 4, 1\t\n"
    "1\t1.5\tI6\tI6\tC\tI\t0\tM\t4, 1, 0\t\n"
    "5/2\t0.5\tiii\tiii\tC\tI\t4\tm\t4, 1, 5\t\n"
    "3\t1\tIV\tI\tC\tIV\t0\tM\t0, 4, 1\t\n"
)
MASKS = {
    "C": [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "C+D": [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "D": [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    "E": [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
    "F": [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    "rest": [0] * 12,
}


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config = self.root / "pilot.toml"
        self.notes_file = self.root / "corpus/notes/example.notes.tsv"
        self.output = self.root / "processed/example.json"
        self.config.write_text(CONFIG, encoding="utf-8")
        self.notes_file.parent.mkdir(parents=True)
        self.notes_file.write_text(NOTES, encoding="utf-8")
        self.harmonies_file = self.root / "corpus/harmonies/example.harmonies.tsv"
        self.harmonies_file.parent.mkdir(parents=True)
        self.harmonies_file.write_text(HARMONIES, encoding="utf-8")
        self.command = [
            sys.executable, str(PROJECT_ROOT / "scripts/prepare_data.py"),
            "--config", str(self.config), "--output", str(self.output),
        ]

    def test_preparation(self):
        result = subprocess.run(self.command, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        snapshot = self.output.read_bytes()
        prepared = json.loads(snapshot)
        self.assertEqual(prepared["config"], tomllib.loads(CONFIG))
        self.assertEqual(Path(prepared["notes_file"]), Path("corpus/notes/example.notes.tsv"))
        self.assertEqual(prepared["time_unit"], "quarter_note")
        self.assertEqual(prepared["nodes"], list(range(12)))
        self.assertEqual(len(prepared["undirected_edges"]), 36)
        self.assertIn([0, 4], prepared["undirected_edges"])
        expected = (
            ("0", "1/4", "C"),
            ("1/4", "1/12", "C"),
            ("1/3", "0", "C+D"),
            ("1/3", "2/3", "C"),
            ("1", "1/4", "C"),
            ("5/4", "1/4", "C"),
            ("3/2", "1/2", "rest"),
            ("2", "1", "E"),
            ("3", "0", "F"),
        )
        self.assertEqual(prepared["states"], [
            {"onset": onset, "duration": duration, "node_features": MASKS[notes]}
            for onset, duration, notes in expected
        ])
        self.assertEqual(self.notes_file.read_text(encoding="utf-8"), NOTES)
        self.assertEqual(self.harmonies_file.read_text(encoding="utf-8"), HARMONIES)
        self.assertEqual(
            [(chord["root"], chord["chord_type"]) for chord in prepared["harmonies"]],
            [(0, "M"), (0, "M"), (4, "m"), (5, "M")],
        )
        examples = prepared["examples"]
        self.assertEqual(
            [(example["query_time"], example["target_harmony_index"]) for example in examples],
            [("5/2", 2), ("3", 3)],
        )
        for example in examples:
            self.assertLessEqual(len(example["context"]), 8)
            for state in example["context"]:
                onset = Fraction(state["onset"])
                duration = Fraction(state["duration"])
                self.assertLess(onset, Fraction(example["query_time"]))
                self.assertLessEqual(onset + duration, Fraction(example["query_time"]))
        self.assertEqual(examples[0]["context"][-1]["duration"], "1/2")
        self.assertEqual(examples[1]["context"][-1]["node_features"], MASKS["E"])

        self.config.write_text(CONFIG.replace("seed = 42", "seed = 7"), encoding="utf-8")
        result = subprocess.run(self.command, cwd=self.root, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(self.output.read_bytes(), snapshot)

        grace = Note(62, Fraction(0), Fraction(0), 1, 1, "grace16", None)
        self.assertEqual(build_states([grace]), [
            TonnetzState(Fraction(0), Fraction(0), tuple(MASKS["D"]))
        ])
        with self.assertRaises(ValueError):
            build_states([])

    def test_failed_preparation(self):
        cases = {
            "missing configuration": None,
            "missing piece setting": CONFIG.replace('piece = "example"\n', ""),
            "missing note file": CONFIG.replace('piece = "example"', 'piece = "missing"'),
            "bad note data": CONFIG,
        }
        self.notes_file.write_text(NOTES.replace("1.25", "-1.25"), encoding="utf-8")
        for name, content in cases.items():
            with self.subTest(case=name):
                self.assert_failed(content)

    def assert_failed(self, content):
        if content is None:
            self.config.unlink(missing_ok=True)
        else:
            self.config.write_text(content, encoding="utf-8")
        result = subprocess.run(self.command, cwd=self.root, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr.strip())
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(self.output.parent.exists())
