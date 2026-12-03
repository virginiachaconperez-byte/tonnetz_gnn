"""Configuration command workflows for valid and invalid inputs."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest

from pydantic import ValidationError

from tonnetz_gnn.config import FoldPlan, load_baseline_config
from tonnetz_gnn.data.preparation import table_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VALID_TOML = (
    'dataset_path = "data/raw/dcml-mozart"\npiece = "K279-1"\n'
    'seed = 42\ncontext_length = 8\n'
)


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.input = self.root / "config.toml"
        self.output = self.root / "results/config.json"
        self.command = [
            sys.executable, str(PROJECT_ROOT / "scripts/validate_config.py"),
            "--config", str(self.input), "--output", str(self.output),
        ]

    def test_config_snapshot(self):
        content = (PROJECT_ROOT / "configs/pilot.toml").read_text(encoding="utf-8")
        self.input.write_text(content, encoding="utf-8")
        result = subprocess.run(self.command, cwd=self.root, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        snapshot = self.output.read_bytes()
        self.assertEqual(json.loads(snapshot), tomllib.loads(content))

        self.input.write_text(VALID_TOML.replace("seed = 42", "seed = 7"), encoding="utf-8")
        result = subprocess.run(self.command, cwd=self.root, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr.strip())
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(self.output.read_bytes(), snapshot)

    def test_fold_plan(self):
        plan = {"test_pieces": ["K284-1"], "chord_types": ["M"],
                "folds": [["K279-1", "K279-2"], ["K280-1"]]}
        self.assertEqual(len(FoldPlan.model_validate(plan).folds), 2)
        subcorpus_plan = {**plan, "folds": [["chopin_mazurkas/BI16-1"], ["K280-1"]]}
        self.assertEqual(len(FoldPlan.model_validate(subcorpus_plan).folds), 2)
        self.assertEqual(
            table_path(Path("corpus"), "harmonies", "chopin_mazurkas/BI16-1"),
            Path("corpus/chopin_mazurkas/harmonies/BI16-1.harmonies.tsv"),
        )
        for name, folds in {
            "sonata in two folds": [["K279-1"], ["K279-2"]],
            "empty fold": [["K279-1"], []],
            "path outside the corpus": [["../K279-1"], ["K280-1"]],
        }.items():
            with self.subTest(case=name), self.assertRaises(ValidationError):
                FoldPlan.model_validate({**plan, "folds": folds})

    def test_equivariant_pair(self):
        tonnetz, unconnected = (
            load_baseline_config(PROJECT_ROOT / f"configs/{name}.toml").model_dump()
            for name in ("equivariant", "equivariant-none")
        )
        self.assertEqual(tonnetz.pop("graph_intervals"), [3, 4, 5])
        self.assertEqual(unconnected.pop("graph_intervals"), [])
        self.assertEqual(tonnetz, unconnected)

    def test_invalid_configs(self):
        cases = {
            "unknown setting": VALID_TOML + "context_lenght = 8\n",
            "missing setting": VALID_TOML.replace("context_length = 8\n", ""),
            "missing piece": VALID_TOML.replace('piece = "K279-1"\n', ""),
            "invalid piece": VALID_TOML.replace("K279-1", "../K279-1"),
            "zero context length": VALID_TOML.replace("context_length = 8", "context_length = 0"),
            "negative seed": VALID_TOML.replace("seed = 42", "seed = -1"),
            "wrong seed type": VALID_TOML.replace("seed = 42", 'seed = "42"'),
            "blank dataset path": VALID_TOML.replace("data/raw/dcml-mozart", "   "),
            "invalid TOML": "seed = [",
            "missing file": None,
        }
        for name, content in cases.items():
            with self.subTest(case=name):
                self.assert_rejected(content)

    def assert_rejected(self, content):
        if content is None:
            self.input.unlink(missing_ok=True)
        else:
            self.input.write_text(content, encoding="utf-8")
        result = subprocess.run(self.command, cwd=self.root, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr.strip())
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(self.output.parent.exists())
