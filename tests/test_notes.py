"""Note import and command checks using a small, invented score table."""

from fractions import Fraction
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from tonnetz_gnn.data.notes import Note, load_notes

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HEADER = "midi\tquarterbeats\tduration_qb\tstaff\tvoice\tgracenote\ttied\textra\n"
ROWS = (
    "60\t0\t0.25\t1\t1\t\t1\tunused\n"
    "72\t1/3\t0\t1\t2\tgrace16\t\tunused\n"
    "60\t1/4\t0.5\t1\t1\t\t-1\tunused\n"
    "48\t0.1\t1\t2\t1\t\t0\tunused\n"
)


class NoteTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "notes.tsv"
        self.command = [
            sys.executable, str(PROJECT_ROOT / "scripts/inspect_notes.py"),
            "--notes", str(self.source),
        ]

    def test_note_import(self):
        self.source.write_text(HEADER + ROWS, encoding="utf-8")
        notes = load_notes(self.source)
        self.assertEqual(notes, [
            Note(60, Fraction(0), Fraction(1, 4), 1, 1, None, 1),
            Note(72, Fraction(1, 3), Fraction(0), 1, 2, "grace16", None),
            Note(60, Fraction(1, 4), Fraction(1, 2), 1, 1, None, -1),
            Note(48, Fraction(1, 10), Fraction(1), 2, 1, None, 0),
        ])

        result = subprocess.run(self.command, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in (
            "Loaded 4 note rows",
            "First note position: 0 quarter-note units",
            "Last note end: 11/10 quarter-note units",
            "Grace note rows: 1",
            "Tied note rows: 3",
        ):
            self.assertIn(expected, result.stdout)
        self.assertEqual(self.source.read_text(encoding="utf-8"), HEADER + ROWS)

    def test_invalid_tables(self):
        cases = {
            "missing column": HEADER.replace("quarterbeats", "beats") + ROWS,
            "duplicate column": HEADER.replace("extra", "midi") + ROWS,
            "empty file": "",
            "no notes": HEADER,
            "malformed header": '"midi\tquarterbeats\n',
            "malformed row": HEADER + '"60\t0\n',
            "invalid pitch": HEADER + ROWS.replace("60\t0\t", "128\t0\t"),
            "invalid time": HEADER + ROWS.replace("1/3", "1/0"),
            "negative duration": HEADER + ROWS.replace("0.25", "-0.25"),
            "invalid staff": HEADER + ROWS.replace("0.25\t1\t", "0.25\t0\t"),
            "invalid tie": HEADER + ROWS.replace("\t-1\t", "\t2\t"),
            "incomplete row": HEADER + "60\t0\n",
            "missing file": None,
        }
        for name, content in cases.items():
            with self.subTest(case=name):
                self.assert_rejected(content)

    def assert_rejected(self, content):
        if content is None:
            self.source.unlink(missing_ok=True)
        else:
            self.source.write_text(content, encoding="utf-8")
        expected_error = FileNotFoundError if content is None else ValueError
        with self.assertRaises(expected_error):
            load_notes(self.source)
        result = subprocess.run(self.command, cwd=self.root, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(str(self.source), result.stderr)
        self.assertNotIn("Traceback", result.stderr)
