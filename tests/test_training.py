"""Baseline commands, seeded repeatability and protection against invalid inputs."""

from dataclasses import replace
from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

from tonnetz_gnn.config import BaselineConfig, load_baseline_config
from tonnetz_gnn.data.alignment import build_chord_examples
from tonnetz_gnn.data.harmonies import Harmony
from tonnetz_gnn.training.data import (
    PITCH_CLASSES, augment_transpositions, chord_classes, encode_split, load_dataset,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG = (
    'dataset_path = "corpus"\ntrain_pieces = ["K279-1"]\n'
    'validation_pieces = ["K280-1"]\ntest_pieces = ["K281-1"]\n'
    'chord_types = ["M", "m"]\nseed = 42\ncontext_length = 3\n'
    'hidden_size = 8\nbatch_size = 8\nlearning_rate = 0.02\nepochs = 30\n'
)


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config = self.root / "baseline.toml"
        self.dataset = self.root / "dataset.json"
        self.output = self.root / "run"
        self.config.write_text(CONFIG, encoding="utf-8")
        for piece in ("K279-1", "K280-1", "K281-1"):
            self.write_piece(piece)
        self.prepare = [
            "--config", str(self.config), "--output", str(self.dataset),
        ]
        self.train = [
            "--config", str(self.config), "--dataset", str(self.dataset),
            "--output", str(self.output),
        ]

    def command(self, script, arguments):
        return subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "scripts" / script), *arguments],
            cwd=self.root, capture_output=True, text=True,
        )

    def write_piece(self, piece):
        notes = "midi\tquarterbeats\tduration_qb\tstaff\tvoice\tgracenote\ttied\n"
        harmonies = (
            "quarterbeats\tduration_qb\tlabel\tchord\tglobalkey\tlocalkey\troot\tchord_type"
            "\tchord_tones\tadded_tones\n"
        )
        for onset in range(12):
            minor = onset % 2 == 1
            midi = 62 if minor else 60
            notes += f"{midi}\t{onset}\t1\t1\t1\t\t\n"
            chord = "ii\tC\tI\t2\tm\t2, -1, 3" if minor else "I\tC\tI\t0\tM\t0, 4, 1"
            label = "ii" if minor else "I"
            harmonies += f"{onset}\t1\t{label}\t{chord}\t\n"
        note_file = self.root / "corpus/notes" / f"{piece}.notes.tsv"
        harmony_file = self.root / "corpus/harmonies" / f"{piece}.harmonies.tsv"
        note_file.parent.mkdir(parents=True, exist_ok=True)
        harmony_file.parent.mkdir(parents=True, exist_ok=True)
        note_file.write_text(notes, encoding="utf-8")
        harmony_file.write_text(harmonies, encoding="utf-8")

    def test_training_workflow(self):
        for variant in ("notes", "chords", "transposed", "tonnetz_gru", "node_gru"):
            with self.subTest(variant=variant):
                self.assert_training_workflow(variant)

    def assert_training_workflow(self, variant):
        representation = "notes" if variant == "notes" else "chords"
        copies = 1 if variant in ("notes", "chords") else PITCH_CLASSES
        settings = CONFIG + f'input_representation = "{representation}"\n'
        if copies == PITCH_CLASSES:
            settings = settings.replace("batch_size = 8", "batch_size = 96")
            settings += "transpose_training = true\n"
        if variant in ("tonnetz_gru", "node_gru"):
            settings += f'architecture = "{variant}"\n'
        self.config.write_text(
            settings, encoding="utf-8",
        )
        self.dataset = self.root / f"{variant}.json"
        self.output = self.root / variant
        self.prepare[-1] = str(self.dataset)
        self.train = [
            "--config", str(self.config), "--dataset", str(self.dataset),
            "--output", str(self.output),
        ]
        if representation == "chords":
            for note_file in (self.root / "corpus/notes").glob("*.tsv"):
                note_file.unlink()

        prepared = self.command("prepare_dataset.py", self.prepare)
        self.assertEqual(prepared.returncode, 0, prepared.stderr)
        if representation == "chords":
            config = load_baseline_config(self.config)
            dataset, _ = load_dataset(self.dataset, config)
            split = encode_split(dataset, "train", config)
            activity = [int(pitch in (0, 4, 7)) for pitch in range(12)]
            root_marker = [int(pitch == 0) for pitch in range(12)]
            self.assertEqual(
                split.inputs[0, 0].tolist(), [*activity, *root_marker, 1, 0, 1],
            )
            self.assertEqual(split.previous_chords[0].item(), 0)
            self.assertNotIn("states", dataset["splits"]["train"][0])
            self.assert_transposition(split, config)

        trained = self.command("train.py", self.train)
        self.assertEqual(trained.returncode, 0, trained.stderr)
        summary = json.loads((self.output / "training.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["source_train_examples"], 11)
        self.assertEqual(summary["train_examples"], 11 * copies)
        self.assertEqual(summary["optimizer_steps"], 60)
        self.assertLess(summary["history"][-1]["train_loss"], summary["history"][0]["train_loss"])
        losses = [epoch["validation"]["log_loss"] for epoch in summary["history"]]
        self.assertEqual(summary["best_epoch"], losses.index(min(losses)) + 1)

        checkpoint_file = self.output / "checkpoint.pt"
        checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
        metrics_file = self.output / "test.json"
        evaluated = self.command("evaluate.py", [
            "--checkpoint", str(checkpoint_file), "--dataset", str(self.dataset),
            "--output", str(metrics_file),
        ])
        self.assertEqual(evaluated.returncode, 0, evaluated.stderr)

        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        self.assertEqual(metrics["test_pieces"], ["K281-1"])
        self.assertEqual(metrics["test_examples"], 11)
        self.assertEqual(len(metrics["predictions"]), 11)
        self.assertEqual(metrics["input_representation"], representation)
        architecture = variant if variant in ("tonnetz_gru", "node_gru") else "gru"
        self.assertEqual(metrics["model"], architecture)
        self.assertEqual(metrics["parameter_count"], checkpoint["parameter_count"])

        self.assertGreaterEqual(metrics["gru"]["top3_accuracy"], metrics["gru"]["accuracy"])
        self.assertGreaterEqual(metrics["gru"]["log_loss"], 0)
        if variant == "chords":
            self.assertGreater(
                metrics["gru"]["accuracy"], metrics["training_frequency_baseline"]["accuracy"],
            )
        if representation == "chords":
            self.assertEqual(metrics["chord_transition_baseline"]["accuracy"], 1)
            # The fixture alternates two chords, so every target changes label.
            changes = metrics["label_changes"]
            changed_transitions = changes["chord_transition_baseline"]["accuracy"]
            self.assertEqual((changes["examples"], changed_transitions), (metrics["test_examples"], 1))
            classes = checkpoint["classes"]
            major_index = classes.index({"root": 0, "chord_type": "M"})
            minor_index = classes.index({"root": 2, "chord_type": "m"})
            self.assertEqual(checkpoint["transition_counts"][major_index][minor_index], 6)
            self.assertEqual(checkpoint["transition_counts"][minor_index][major_index], 5)

        validation_file = self.output / "validation.json"
        evaluated = self.command("evaluate.py", [
            "--checkpoint", str(checkpoint_file), "--dataset", str(self.dataset),
            "--split", "validation", "--output", str(validation_file),
        ])
        self.assertEqual(evaluated.returncode, 0, evaluated.stderr)
        validation = json.loads(validation_file.read_text(encoding="utf-8"))
        self.assertEqual(validation["evaluation_split"], "validation")
        self.assertEqual(validation["validation_examples"], 11)
        self.assertNotIn("test_examples", validation)

        second_output = self.root / f"{variant}-repeat"
        repeat_arguments = self.train[:-1] + [str(second_output)]
        repeated = self.command("train.py", repeat_arguments)
        self.assertEqual(repeated.returncode, 0, repeated.stderr)
        second = torch.load(second_output / "checkpoint.pt", map_location="cpu", weights_only=True)
        self.assertTrue(all(
            torch.equal(weights, second["state_dict"][name])
            for name, weights in checkpoint["state_dict"].items()
        ))

        snapshot = checkpoint_file.read_bytes()
        rejected = self.command("train.py", self.train)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertNotIn("Traceback", rejected.stderr)
        self.assertEqual(checkpoint_file.read_bytes(), snapshot)

        if architecture != "gru":
            checkpoint["state_dict"]["aggregation"].zero_()
            torch.save(checkpoint, checkpoint_file)
            rejected = self.command("evaluate.py", [
                "--checkpoint", str(checkpoint_file), "--dataset", str(self.dataset),
                "--split", "validation", "--output", str(self.output / "invalid.json"),
            ])
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("connections differ", rejected.stderr)
            self.assertFalse((self.output / "invalid.json").exists())

    def assert_transposition(self, split, config):
        snapshot = split.inputs.clone()
        expanded = augment_transpositions(split, config)
        self.assertEqual(len(expanded.targets), PITCH_CLASSES * len(split.targets))
        self.assertTrue(torch.equal(split.inputs, snapshot))
        first_shift = len(split.targets)
        activity = [int(pitch in (1, 5, 8)) for pitch in range(PITCH_CLASSES)]
        root_marker = [int(pitch == 1) for pitch in range(PITCH_CLASSES)]
        self.assertEqual(
            expanded.inputs[first_shift, 0].tolist(), [*activity, *root_marker, 1, 0, 1],
        )
        classes = chord_classes(config)
        self.assertEqual(
            classes[expanded.targets[first_shift].item()], {"root": 3, "chord_type": "m"},
        )
        self.assertEqual(
            classes[expanded.previous_chords[first_shift].item()], {"root": 1, "chord_type": "M"},
        )
        self.assertEqual(expanded.locations[first_shift]["transposition_semitones"], 1)

        quality_and_duration = slice(2 * PITCH_CLASSES, None)
        self.assertTrue(torch.equal(
            expanded.inputs[..., quality_and_duration],
            split.inputs[..., quality_and_duration].repeat(PITCH_CLASSES, 1, 1),
        ))
        self.assertTrue(torch.equal(expanded.lengths, split.lengths.repeat(PITCH_CLASSES)))
        self.assertTrue(torch.equal(expanded.inputs[:len(split.targets)], split.inputs))

    def test_invalid_training_inputs(self):
        settings = load_baseline_config(self.config).model_dump()
        settings["validation_pieces"] = ["K279-2"]
        with self.assertRaises(ValueError):
            BaselineConfig.model_validate(settings)

        settings["validation_pieces"] = ["K280-1"]
        settings["input_representation"] = "notes"
        settings["transpose_training"] = True
        with self.assertRaisesRegex(ValueError, "requires chord inputs"):
            BaselineConfig.model_validate(settings)

        settings["transpose_training"] = False
        settings["architecture"] = "tonnetz_gru"
        with self.assertRaisesRegex(ValueError, "Node encoders require chord inputs"):
            BaselineConfig.model_validate(settings)

        settings["input_representation"] = "unknown"
        with self.assertRaises(ValueError):
            BaselineConfig.model_validate(settings)

        result = self.command("prepare_dataset.py", self.prepare)
        self.assertEqual(result.returncode, 0, result.stderr)
        dataset = json.loads(self.dataset.read_text(encoding="utf-8"))
        example = dataset["splits"]["train"][0]["examples"][0]
        example["context"][0]["onset"] = example["query_time"]
        self.dataset.write_text(json.dumps(dataset), encoding="utf-8")
        rejected = self.command("train.py", self.train)
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("future notes", rejected.stderr)
        self.assertNotIn("Traceback", rejected.stderr)
        self.assertFalse(self.output.exists())

        major = Harmony(Fraction(0), Fraction(1), 0, "M", (0, 4, 7), "I")
        repeated = replace(major, onset=Fraction(1), source_label="I6")
        minor = Harmony(Fraction(2), Fraction(1), 2, "m", (2, 5, 9), "ii")
        final = replace(major, onset=Fraction(3))
        examples = build_chord_examples([major, repeated, minor, final], 1)
        self.assertEqual([example.target_harmony_index for example in examples], [2, 3])
        self.assertEqual(examples[0].context[0].duration, Fraction(2))
        self.assertEqual(examples[1].context, (minor,))
        changed_target = replace(minor, root=9, pitch_classes=(0, 4, 9))
        changed = build_chord_examples([major, repeated, changed_target, final], 1)
        self.assertEqual(examples[0].context, changed[0].context)
        self.assertEqual(major.duration, Fraction(1))
        with self.assertRaises(ValueError):
            build_chord_examples([major, minor], 0)

        self.config.write_text(CONFIG + 'input_representation = "chords"\n', encoding="utf-8")
        self.dataset = self.root / "chords.json"
        self.prepare[-1] = str(self.dataset)
        result = self.command("prepare_dataset.py", self.prepare)
        self.assertEqual(result.returncode, 0, result.stderr)
        config = load_baseline_config(self.config)
        with self.assertRaisesRegex(ValueError, "input representation"):
            load_dataset(self.dataset, config.model_copy(update={"input_representation": "notes"}))
        dataset, _ = load_dataset(self.dataset, config)
        context = dataset["splits"]["train"][0]["examples"][0]["context"][0]
        context["onset"] = "1"
        with self.assertRaisesRegex(ValueError, "future notes or chords"):
            encode_split(dataset, "train", config)
