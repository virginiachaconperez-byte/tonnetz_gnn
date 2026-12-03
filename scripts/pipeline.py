"""Chord analysis from notes: find the chord segments, then name each one.

Fixed before the first run.
Segmenters; every segmentation covers the span of a piece's annotations.
  tonal centroid, pitch class: peak picking on the change scores of
    harmonic_change.py with one-quarter-note windows, the better window there
    for both. A point where the notes change becomes a boundary if its score
    reaches the threshold and no point within the minimum distance on either
    side scores higher (on equal scores the earlier point wins). For each
    held-out fold, the threshold (quantile 0.00, 0.05, ..., 0.95 of the
    training scores) and the minimum distance (0, 1/4, 1/2, 1 or 2 quarter
    notes) maximise the segmentation score on the four training folds; ties go
    to the smaller distance, then the lower threshold.
  oracle: the annotated chord changes (a new root or type).
  beat: one segment per beat, counted from each bar line. A beat is the
    time-signature denominator, or three of them when the numerator is a
    multiple of 3 above 3 (compound metres such as 6/8).
Recognisers, trained on annotated chords with the features, epochs (60) and
seeds (1-5) of recognition.py: "tonnetz", the directional graph model on steps
3, 4 and 5 with two layers, and "pitch-class profile", its one-hidden-layer
network. The held-out fold stays unseen: each model trains on three training
folds and keeps the epoch with the lowest log loss on the fourth, the one after
the held-out fold in plan order. A segment is described by the notes sounding
in it, like an annotated chord; a segment without notes gets no label.
Metrics, standard in chord estimation (as in mir_eval):
  accuracy: time-weighted chord symbol recall, the share of annotated time
    with the right root and type, over chords whose type is in the plan;
  segmentation: over = 1 - directional Hamming distance of the reference
    within the estimate, under = the same with the roles swapped, and
    score = min(over, under). Adjacent annotated chords with the same root
    and type form one reference segment.
Time is pooled over the pieces of a fold. Mozart: each fold of
configs/folds-all-movements.toml is held out once. Shift test: groups 1-5 of
configs/folds-romantic.toml, scored with each Mozart fold's models and
thresholds.
Hypotheses:
  H3a with each recogniser, tonal-centroid segmentation gives higher accuracy
      than pitch-class segmentation on Mozart: the mean paired difference
      across folds is above zero and it is positive in at least 4 of 5 folds.
  H3b with tonal-centroid segmentation on Mozart, the Tonnetz recogniser is
      at least as good as the profile network: the mean paired difference
      (Tonnetz minus profile) is at least -0.5 points; the ten six-neighbour
      graphs of recognition.py lay within 0.4 points of each other.
The Romantic results are checked with the same criteria, as a secondary test.
"""

import argparse
from bisect import bisect_left, bisect_right
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
import math
from pathlib import Path
import statistics

import torch

from harmonic_change import _candidates, chord_changes
from recognition import EPOCHS, SEEDS, _examples, _features, _fit
from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import load_fold_plan
from tonnetz_gnn.data.harmonies import MAX_DURATION_DENOMINATOR, Harmony, load_harmonies
from tonnetz_gnn.data.notes import Note, load_notes
from tonnetz_gnn.data.preparation import table_path
from tonnetz_gnn.data.recognition import chord_notes
from tonnetz_gnn.data.tables import outside_timeline, read_rows
from tonnetz_gnn.data.tonnetz import PITCH_CLASSES
from tonnetz_gnn.evaluation.summary import per_fold

WINDOW = Fraction(1)
QUANTILES = [step / 20 for step in range(20)]
DISTANCES = (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2))
PEAK_SEGMENTERS = ("tonal centroid", "pitch class")
SEGMENTERS = (*PEAK_SEGMENTERS, "oracle", "beat")
RECOGNISERS = {"tonnetz": [3, 4, 5], "pitch-class profile": None}
LAYERS = 2
MARGIN = 0.005
CORPORA = ("mozart", "romantic")


@dataclass(frozen=True)
class Segment:
    """A stretch of score time; chord_notes reads only onset and duration."""

    onset: Fraction
    duration: Fraction


@dataclass(frozen=True)
class Piece:
    notes: list[Note]
    harmonies: list[Harmony]
    reference: list[Fraction]  # boundaries, from the first chord's onset to the last one's end
    beats: list[Fraction]
    # Change points of each peak segmenter for each minimum distance: (onset, score) pairs.
    peaks: dict[str, dict[Fraction, list[tuple[Fraction, float]]]]
    scores: dict[str, list[float]]


def _beats(path: Path) -> list[Fraction]:
    times = set()
    for _, row in read_rows(path, {"quarterbeats", "duration_qb", "timesig"}):
        if outside_timeline(row):
            continue
        bar = Fraction(row["quarterbeats"])
        length = Fraction(row["duration_qb"]).limit_denominator(MAX_DURATION_DENOMINATOR)
        upper, lower = (int(part) for part in row["timesig"].split("/"))
        beat = Fraction(4, lower) * (3 if upper % 3 == 0 and upper > 3 else 1)
        times.update(bar + beat * count for count in range(math.ceil(length / beat)))
    return sorted(times)


def _peaks(onsets: list[Fraction], scores: list[float], distance: Fraction) -> list:
    """(onset, score) of each point that no point within `distance` beats."""
    found = []
    for index, (onset, score) in enumerate(zip(onsets, scores, strict=True)):
        left = bisect_left(onsets, onset - distance)
        right = bisect_right(onsets, onset + distance)
        if all(other < score for other in scores[left:index]) and all(
            other <= score for other in scores[index + 1 : right]
        ):
            found.append((onset, score))
    return found


def _load(corpus: Path, piece: str) -> Piece:
    harmonies = load_harmonies(table_path(corpus, "harmonies", piece))
    start, end = harmonies[0].onset, harmonies[-1].onset + harmonies[-1].duration
    points = [item for item in _candidates(corpus, piece, WINDOW) if start < item[0] < end]
    onsets = [item[0] for item in points]
    scores = {"pitch class": [item[1] for item in points], "tonal centroid": [item[2] for item in points]}
    beats = [time for time in _beats(table_path(corpus, "measures", piece)) if start < time < end]
    return Piece(
        notes=load_notes(table_path(corpus, "notes", piece)),
        harmonies=harmonies,
        reference=[start, *chord_changes(harmonies), end],
        beats=[start, *beats, end],
        peaks={
            name: {distance: _peaks(onsets, values, distance) for distance in DISTANCES}
            for name, values in scores.items()
        },
        scores=scores,
    )


def _boundaries(piece: Piece, segmenter: str, setting: dict | None) -> list[Fraction]:
    if segmenter == "oracle":
        return piece.reference
    if segmenter == "beat":
        return piece.beats
    peaks = piece.peaks[segmenter][setting["distance"]]
    chosen = [onset for onset, score in peaks if score >= setting["threshold"]]
    return [piece.reference[0], *chosen, piece.reference[-1]]


def _fragmented(boundaries: list[float], cuts: list[float]) -> float:
    """Time of each segment outside its longest part once cut at `cuts`, summed."""
    total = 0.0
    for start, end in pairwise(boundaries):
        points = [start, *cuts[bisect_right(cuts, start) : bisect_left(cuts, end)], end]
        total += end - start - max(later - earlier for earlier, later in pairwise(points))
    return total


def _segmentation(pieces: list[Piece], estimates: list[list[Fraction]]) -> dict[str, float]:
    """Directional Hamming over- and under-segmentation, pooled over the pieces."""
    over = under = duration = 0.0
    segments = references = 0
    for piece, estimate in zip(pieces, estimates, strict=True):
        reference = [float(time) for time in piece.reference]
        estimated = [float(time) for time in estimate]
        over += _fragmented(reference, estimated)
        under += _fragmented(estimated, reference)
        duration += reference[-1] - reference[0]
        segments += len(estimate) - 1
        references += len(reference) - 1
    over, under = 1 - over / duration, 1 - under / duration
    return {
        "over": over,
        "under": under,
        "score": min(over, under),
        "segments_per_reference_segment": segments / references,
    }


def _tune(pieces: list[Piece], segmenter: str) -> dict:
    """Threshold and minimum distance with the best pooled segmentation score."""
    ranked = sorted(score for piece in pieces for score in piece.scores[segmenter])
    grid = [
        {"distance": distance, "quantile": quantile, "threshold": ranked[int(quantile * len(ranked))]}
        for distance in DISTANCES
        for quantile in QUANTILES
    ]
    for setting in grid:
        estimates = [_boundaries(piece, segmenter, setting) for piece in pieces]
        setting["training_score"] = _segmentation(pieces, estimates)["score"]
    # max keeps the first of equal scores: the smaller distance, then the lower threshold.
    return max(grid, key=lambda setting: setting["training_score"])


def _segment_nodes(piece: Piece, boundaries: list[Fraction]) -> tuple[list, list[int]]:
    """Recogniser inputs of the segments that contain notes, and their positions."""
    segments = [Segment(start, end - start) for start, end in pairwise(boundaries)]
    position = {segment.onset: index for index, segment in enumerate(segments)}
    nodes, positions = [], []
    for chord in chord_notes(piece.notes, segments):
        bass = [float(pitch == chord.bass) for pitch in range(PITCH_CLASSES)]
        nodes.append(list(zip(chord.activity, bass, strict=True)))
        positions.append(position[chord.harmony.onset])
    return nodes, positions


def _correct_time(
    piece: Piece, boundaries: list[Fraction], labels: list, chord_types: list[str]
) -> tuple[float, float]:
    """Annotated time of the plan's chord types, and the part of it labelled correctly."""
    total = correct = Fraction(0)
    for harmony in piece.harmonies:
        if harmony.chord_type not in chord_types:
            continue
        end = harmony.onset + harmony.duration
        total += harmony.duration
        first = bisect_right(boundaries, harmony.onset) - 1
        for index in range(first, bisect_left(boundaries, end)):
            if labels[index] == (harmony.root, harmony.chord_type):
                correct += min(end, boundaries[index + 1]) - max(harmony.onset, boundaries[index])
    return float(total), float(correct)


def _run_fold(train: dict, validation: dict, inputs: dict, type_count: int, epochs: int) -> dict:
    """Predicted class of every segment, per recogniser and seed."""
    torch.set_num_threads(1)
    predictions = {model: [] for model in RECOGNISERS}
    for model, intervals in RECOGNISERS.items():
        for seed in SEEDS:
            network = _fit(
                model, intervals, seed, train, validation, type_count, epochs,
                directional=True, layers=LAYERS,
            )
            predictions[model].append(_predict(network, model, inputs))
    return predictions


def _predict(network: torch.nn.Module, model: str, inputs: dict) -> dict[str, list[int]]:
    with torch.no_grad():
        return {
            name: network(_features(nodes, model)).argmax(dim=1).tolist()
            for name, nodes in inputs.items()
        }


def _merge(examples: list[dict]) -> dict:
    return {
        "nodes": torch.cat([part["nodes"] for part in examples]),
        "tones": [tones for part in examples for tones in part["tones"]],
        "targets": torch.cat([part["targets"] for part in examples]),
    }


def _accuracy(part: dict, classes: list[int], chord_types: list[str]) -> float:
    """Time-weighted chord symbol recall pooled over pieces; classes run across pieces."""
    total = correct = 0.0
    start = 0
    segments = zip(part["pieces"], part["estimates"], part["positions"], strict=True)
    for piece, boundaries, found in segments:
        labels = [None] * (len(boundaries) - 1)
        for index, value in zip(found, classes[start : start + len(found)], strict=True):
            labels[index] = (value // len(chord_types), chord_types[value % len(chord_types)])
        start += len(found)
        piece_total, piece_correct = _correct_time(piece, boundaries, labels, chord_types)
        total, correct = total + piece_total, correct + piece_correct
    return correct / total


def _segmented(pieces: list[Piece], segmenter: str, setting: dict | None) -> dict:
    """Boundaries of every piece, and recogniser inputs of the segments with notes."""
    estimates = [_boundaries(piece, segmenter, setting) for piece in pieces]
    found = [_segment_nodes(piece, bounds) for piece, bounds in zip(pieces, estimates, strict=True)]
    return {
        "pieces": pieces,
        "estimates": estimates,
        "nodes": [row for nodes, _ in found for row in nodes],
        "positions": [where for _, where in found],
    }


def _prepare_fold(mozart: list, romantic: list, examples: list, held_out: int) -> tuple:
    """Tune the segmenters on the training folds; segment the held-out fold and the Romantic pieces.

    Returns the fold's record, the training job and the segmented test pieces.
    """
    inner = (held_out + 1) % len(mozart)
    training = [piece for number, fold in enumerate(mozart) if number != held_out for piece in fold]
    settings = {name: _tune(training, name) for name in PEAK_SEGMENTERS}
    tested = {
        (corpus, segmenter): _segmented(pieces, segmenter, settings.get(segmenter))
        for corpus, pieces in zip(CORPORA, (mozart[held_out], romantic), strict=True)
        for segmenter in SEGMENTERS
    }
    record = {
        "held_out": held_out + 1,
        "epoch_selection_fold": inner + 1,
        "settings": {
            name: {**setting, "distance": str(setting["distance"])}
            for name, setting in settings.items()
        },
        "segmentation": {corpus: {} for corpus in CORPORA},
    }
    for (corpus, segmenter), part in tested.items():
        record["segmentation"][corpus][segmenter] = _segmentation(part["pieces"], part["estimates"])
    others = [number for number in range(len(mozart)) if number not in (held_out, inner)]
    train = _merge([examples[number] for number in others])
    inputs = {key: torch.tensor(part["nodes"]) for key, part in tested.items()}
    print(f"fold {held_out + 1}: {record['settings']}", flush=True)
    return record, (train, examples[inner], inputs), tested


def _fold_accuracy(tested: dict, predicted: dict, chord_types: list[str]) -> dict:
    """Seed-mean accuracy for each corpus, recogniser and segmenter."""
    accuracy = {corpus: {model: {} for model in RECOGNISERS} for corpus in CORPORA}
    for key, part in tested.items():
        corpus, segmenter = key
        for model, seeds in predicted.items():
            accuracy[corpus][model][segmenter] = statistics.mean(
                _accuracy(part, seed[key], chord_types) for seed in seeds
            )
    return accuracy


def _paired(first: list[float], second: list[float]) -> dict:
    return per_fold([one - two for one, two in zip(first, second, strict=True)])


def _summary(folds: list[dict]) -> dict:
    accuracy = {
        corpus: {
            model: {
                segmenter: per_fold([fold["accuracy"][corpus][model][segmenter] for fold in folds])
                for segmenter in SEGMENTERS
            }
            for model in RECOGNISERS
        }
        for corpus in CORPORA
    }
    segmentation = {
        corpus: {
            segmenter: {
                metric: per_fold([fold["segmentation"][corpus][segmenter][metric] for fold in folds])
                for metric in folds[0]["segmentation"][corpus][segmenter]
            }
            for segmenter in SEGMENTERS
        }
        for corpus in CORPORA
    }
    hypotheses = {}
    for corpus in CORPORA:
        values = accuracy[corpus]
        h3a = {
            model: _paired(
                values[model]["tonal centroid"]["per_fold"], values[model]["pitch class"]["per_fold"]
            )
            for model in RECOGNISERS
        }
        h3b = {
            segmenter: _paired(
                values["tonnetz"][segmenter]["per_fold"],
                values["pitch-class profile"][segmenter]["per_fold"],
            )
            for segmenter in SEGMENTERS
        }
        hypotheses[corpus] = {
            "H3a tonal centroid - pitch class": h3a,
            "H3a holds": all(
                gap["mean"] > 0 and sum(value > 0 for value in gap["per_fold"]) >= 4
                for gap in h3a.values()
            ),
            "H3b tonnetz - pitch-class profile": h3b,
            "H3b holds": h3b["tonal centroid"]["mean"] >= -MARGIN,
        }
    return {"accuracy": accuracy, "segmentation": segmentation, "hypotheses": hypotheses}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, default=Path("configs/folds-all-movements.toml"))
    parser.add_argument("--shift-folds", type=Path, default=Path("configs/folds-romantic.toml"))
    parser.add_argument("--corpus", type=Path, default=Path("data/raw/dcml-mozart"))
    parser.add_argument("--output", type=Path, required=True, help="New results directory.")
    parser.add_argument("--jobs", type=int, default=4, help="Folds trained in parallel processes.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="60 in the fixed design.")
    args = parser.parse_args()
    try:
        args.output.mkdir(parents=True, exist_ok=False)
        plan, shift = load_fold_plan(args.folds), load_fold_plan(args.shift_folds)
        types = plan.chord_types
        mozart = [[_load(args.corpus, piece) for piece in fold] for fold in plan.folds]
        romantic = [
            _load(Path(shift.dataset_path), piece) for fold in shift.folds for piece in fold
        ]
        examples = [_examples(args.corpus, fold, types) for fold in plan.folds]
        prepared = [
            _prepare_fold(mozart, romantic, examples, held_out) for held_out in range(len(mozart))
        ]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [
                pool.submit(_run_fold, *job, len(types), args.epochs) for _, job, _ in prepared
            ]
            predictions = [future.result() for future in futures]
        folds = []
        for (record, _, tested), predicted in zip(prepared, predictions, strict=True):
            folds.append({**record, "accuracy": _fold_accuracy(tested, predicted, types)})
        report = {
            "design": __doc__,
            "epochs": args.epochs,
            "pieces": {"mozart": [len(fold) for fold in mozart], "romantic": len(romantic)},
            "folds": folds,
            **_summary(folds),
        }
        save_json(report, args.output / "summary.json")
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    for corpus in CORPORA:
        for segmenter in SEGMENTERS:
            cells = "  ".join(
                f"{model} {100 * report['accuracy'][corpus][model][segmenter]['mean']:5.1f}"
                for model in RECOGNISERS
            )
            seg = report["segmentation"][corpus][segmenter]
            print(
                f"{corpus:9} {segmenter:15} {cells}  over {seg['over']['mean']:.3f}"
                f"  under {seg['under']['mean']:.3f}"
            )
        verdict = report["hypotheses"][corpus]
        print(f"{corpus:9} H3a {verdict['H3a holds']}  H3b {verdict['H3b holds']}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
