"""Does Tonnetz ambiguity predict where two harmonic analyses of the same music disagree?

Fixed before the first real run. Data: When in Rome (revision 1c61fe41), whose
RomanText files hold the DCML analyses and second analyses of the same
movements, read with music21. Sounding notes come from the local DCML note
tables. Pairs:
  main: Mozart sonatas DCML vs analysis_DT.txt (theorists collected by
        Tymoczko); Beethoven sonatas DCML vs analysis_DT.txt and DCML vs BPS-FH
        (the file crediting Chen and Su alone);
  secondary, reported separately because their second analysis is credited to
        "Tymoczko and his computer": Chopin mazurkas and Corelli trio sonatas,
        DCML vs analysis_DT.txt.

Excluded: K284 and the test pieces of configs/folds-romantic.toml; pairs whose
DCML conversion puts under 90% of its chord changes on a local DCML harmony
onset (bar and beat do not match the note tables); pairs whose roots differ at
over 90% of positions (not the same music). Fixed after the smoke run: the
check first counted a chord restated at a new bar as an onset, but the DCML
table holds it as one chord, so movements with long chords failed it.

Positions: every chord onset of either analysis, quantised to 1/48 quarter
note, where both analyses have a chord; each lasts until the next onset of
either. Positions without sounding notes are dropped. Disagreement: primary,
the two chords have different roots; secondary, different pitch-class sets.

Scores, higher meaning more ambiguous, from the share of the position each
pitch class sounds. tonnetz: minus the margin between the two major or minor
triads with the smallest mean Tonnetz distance from the sounding notes.
template: minus the margin between the two triad templates with the highest
cosine similarity. entropy: entropy of the chord recogniser of
scripts/recognition.py (directional Tonnetz, two layers, seed 1, 60 epochs),
trained on four folds of configs/folds-all-movements.toml with the fifth for
early stopping, as there; a Mozart movement is scored by the model that held
out its fold, other pieces by the mean entropy of all five.

Each score's AUC for disagreement, with a 95% percentile interval from 2000
bootstrap resamples (seed 0) of movements; both pairs of a Beethoven movement
are resampled together.

Hypothesis: H4 in the main group, the tonnetz score predicts primary
disagreement better than the template score: its AUC minus the template AUC
has a 95% interval above zero. Everything else is exploratory.

Follow-up, fixed after H4 was rejected and before these pairs were run. Two
more groups, whose notes come from scores read with music21: the TAVERN
variation sets by Mozart and Beethoven (encoder A against encoder B, from
data/raw/tavern, CC BY-SA 4.0) and the Bach chorales (the When in Rome
analysis against the Bach Chorales Melody-Harmony corpus, scores from the
music21 corpus). Bar starts come from the score's first part; the alignment
check uses note onsets in place of DCML harmony onsets, with the same 90%
threshold. H4b: in each of the two groups, the tonnetz score's AUC for a
different root minus the template AUC has a 95% interval above zero.
Post hoc, added after seeing that entropy beat both margins: two plain scores,
the number of sounding pitch classes and the position's length in quarter
notes, show whether entropy tracks something simpler. They are reported for
every group and are not hypotheses.

Fixed after the first follow-up run, when code review showed that note onsets
fall on almost every beat, so the onset check also passes scores shifted by a
beat: a score pair is now kept only if the share of sounding activity on the
first analysis's chord tones is at least FIT_MARGIN higher with the true bar
starts than with bar starts moved by one or two quarter notes. In the DCML
pairs this share is about 0.9 against 0.45. Both follow-up runs are reported.
"""

import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import importlib
import json
from pathlib import Path
import re
import sys

from music21 import converter, corpus, roman, stream
from music21.exceptions21 import Music21Exception
import numpy
import torch

from tonnetz_gnn.artifacts import save_json
from tonnetz_gnn.cli import error_message
from tonnetz_gnn.config import load_fold_plan
from tonnetz_gnn.data.harmonies import Harmony, load_harmonies
from tonnetz_gnn.data.notes import Note, load_notes
from tonnetz_gnn.data.preparation import table_path
from tonnetz_gnn.data.recognition import chord_notes
from tonnetz_gnn.data.tables import outside_timeline, read_rows
from tonnetz_gnn.data.tonnetz import PITCH_CLASSES
from tonnetz_gnn.evaluation.disagreement import auc, template_ambiguity, tonnetz_ambiguity

# Scripts are not a package; reuse the recogniser from scripts/recognition.py.
sys.path.insert(0, str(Path(__file__).parent))
recognition = importlib.import_module("recognition")

GRID = 48
MIN_ALIGNED = 0.9
FIT_MARGIN = 0.1
FIT_SHIFTS = (1, 2)
MAX_ROOT_DISAGREEMENT = 0.9
RESAMPLES = 2000
RECOGNISER_STEPS = [3, 4, 5]
# When in Rome folder -> group, DCML dataset, subcorpus prefix of the piece name.
CORPORA = {
    "Piano_Sonatas/Mozart,_Wolfgang_Amadeus": ("Mozart", "dcml-mozart", ""),
    "Piano_Sonatas/Beethoven,_Ludwig_van": ("Beethoven", "dcml-romantic", "beethoven_piano_sonatas/"),
    "Keyboard_Other/Chopin,_Frédéric": ("Chopin", "dcml-romantic", "chopin_mazurkas/"),
    "Chamber_Other/Corelli,_Arcangelo": ("Corelli", "dcml-distant-listening", "corelli/"),
}
# Follow-up pairs with notes from scores: folder -> pair name, second analysis.
SCORE_CORPORA = {
    "Variations_and_Grounds/Mozart,_Wolfgang_Amadeus": ("Mozart TAVERN A~B", "analysis_B.txt"),
    "Variations_and_Grounds/Beethoven,_Ludwig_van": ("Beethoven TAVERN A~B", "analysis_B.txt"),
    "Early_Choral/Bach,_Johann_Sebastian/Chorales": ("Bach chorales WiR~BCMH", "analysis_BCMH.txt"),
}
GROUPS = {
    "main": ("Mozart DCML~DT", "Beethoven DCML~DT", "Beethoven DCML~BPS"),
    "TAVERN": ("Mozart TAVERN A~B", "Beethoven TAVERN A~B"),
    "Bach chorales": ("Bach chorales WiR~BCMH",),
}
SCORES = ("tonnetz", "template", "entropy", "notes", "duration")
LABELS = ("root", "pitch set")
TABLES = ("notes", "harmonies", "measures")


def _analyst(path: Path) -> str:
    found = re.search(r"^Analyst:(.*)$", path.read_text(encoding="utf-8"), re.M)
    return found.group(1).strip() if found else ""


def _second_analyses(folder: Path) -> dict[str, Path]:
    """The DT and BPS analyses present in a movement folder."""
    found = {"DT": folder / "analysis_DT.txt"}
    for candidate in folder.glob("analysis*.txt"):
        if _analyst(candidate).startswith("Tsung-Ping Chen"):
            found["BPS"] = candidate
    return {source: path for source, path in found.items() if path.exists()}


def _dcml_files(wir: Path) -> list[tuple[Path, tuple[str, str, str]]]:
    """Each DCML analysis in the corpora used, with its corpus settings."""
    return [
        (path, settings)
        for folder_name, settings in CORPORA.items()
        for path in sorted((wir / "Corpus" / folder_name).rglob("analysis*.txt"))
        if "DCML" in _analyst(path)
    ]


def _exclude(excluded: dict, pair: dict, reason: str) -> None:
    excluded.setdefault(pair["pair"], {}).setdefault(reason, []).append(pair["piece"])


def _pairs(wir: Path, raw: Path, held_out: set[str]) -> tuple[list[dict], dict]:
    """Every DCML analysis with a DT or BPS analysis of the same movement."""
    pairs, excluded = [], {}
    for dcml, (group, dataset, prefix) in _dcml_files(wir):
        title = re.search(r"^Title: (\S+)", dcml.read_text(encoding="utf-8"), re.M).group(1)
        piece = prefix + title
        reason = None
        if title.startswith("K284") or piece in held_out:
            reason = "held out"
        elif not all(table_path(raw / dataset, kind, piece).exists() for kind in TABLES):
            reason = "no local DCML tables"
        found = [
            {
                "pair": f"{group} DCML~{source}",
                "piece": piece,
                "dataset": raw / dataset,
                "first": dcml,
                "other": other,
                "movement": str(dcml.parent),
            }
            for source, other in _second_analyses(dcml.parent).items()
        ]
        if reason is None:
            pairs.extend(found)
            continue
        for pair in found:
            _exclude(excluded, pair, reason)
    return pairs, excluded


def _score_pairs(wir: Path, raw: Path) -> tuple[list[dict], dict]:
    """Two analyses of the same music whose notes come from a score."""
    pairs, excluded = [], {}
    for folder_name, (name, second) in SCORE_CORPORA.items():
        for other in sorted((wir / "Corpus" / folder_name).rglob(second)):
            folder = other.parent
            if "Chorales" in folder_name:
                remote = json.loads((folder / "remote.json").read_text(encoding="utf-8"))
                score = "corpus:" + remote["remote_score_music21"]
            else:
                # Some When in Rome "krn" links serve MusicXML; it was saved as .xml.
                found = [raw / "tavern" / f"{folder.name}{suffix}" for suffix in (".krn", ".xml")]
                score = str(next((path for path in found if path.exists()), found[0]))
            pair = {"pair": name, "piece": folder.name, "first": folder / "analysis.txt",
                    "other": other, "score": score, "movement": str(folder)}
            if score.startswith("corpus:") or Path(score).exists():
                pairs.append(pair)
            else:
                _exclude(excluded, pair, "no local score")
    return pairs, excluded


def _quantise(value) -> Fraction:
    return Fraction(round(float(value) * GRID), GRID)


def _bar_starts(dataset: Path, piece: str) -> dict[int, Fraction]:
    """Quarterbeat of the first measure count of each measure number."""
    starts = {}
    for _, row in read_rows(table_path(dataset, "measures", piece), {"mn", "quarterbeats"}):
        if not outside_timeline(row) and row["quarterbeats"].strip():
            starts.setdefault(int(row["mn"]), Fraction(row["quarterbeats"]))
    return starts


def _score_timeline(score_name: str) -> tuple[dict, list[Note], set[Fraction]]:
    """Bar starts, notes and note onsets of a score, in quarter notes."""
    if score_name.startswith("corpus:"):
        score = corpus.parse(score_name.removeprefix("corpus:"))
    else:
        score = converter.parse(score_name)
    starts = {}
    for measure in score.parts[0].getElementsByClass(stream.Measure):
        starts.setdefault(measure.number, _quantise(measure.offset))
    notes = [
        Note(pitch.midi, _quantise(element.offset), _quantise(element.quarterLength), 1, 1, None, None)
        for element in score.flatten().notes
        for pitch in element.pitches
    ]
    return starts, notes, {note.onset for note in notes}


def _dcml_timeline(dataset: Path, piece: str) -> tuple[dict, list[Note], set[Fraction]]:
    """Bar starts, notes and harmony onsets from the DCML tables."""
    harmonies = load_harmonies(table_path(dataset, "harmonies", piece))
    notes = load_notes(table_path(dataset, "notes", piece))
    return _bar_starts(dataset, piece), notes, {_quantise(harmony.onset) for harmony in harmonies}


def _chords(path: Path, starts: dict[int, Fraction]) -> list[tuple]:
    """(onset, end, root, pitch classes) of each Roman numeral, on the DCML timeline."""
    chords = []
    for numeral in converter.parse(path, format="romanText").recurse().getElementsByClass(
        roman.RomanNumeral
    ):
        if numeral.measureNumber not in starts:
            continue  # first endings and bars missing from the note tables
        onset = _quantise(starts[numeral.measureNumber] + Fraction(numeral.offset))
        end = _quantise(onset + Fraction(numeral.quarterLength))
        if end > onset:
            chords.append((onset, end, numeral.root().pitchClass, frozenset(numeral.pitchClasses)))
    return sorted(chords, key=lambda chord: chord[0])


def _chord_tone_share(chords: list[tuple], notes: list[Note]) -> float:
    """Mean share of each chord's sounding activity that falls on its chord tones."""
    segments = [Harmony(chord[0], chord[1] - chord[0], 0, "", (), "") for chord in chords]
    tones = {chord[0]: chord[3] for chord in chords}
    shares = []
    for sounding in chord_notes(notes, segments):
        chord_tones = tones[sounding.harmony.onset]
        on_tones = sum(share for pitch, share in enumerate(sounding.activity) if pitch in chord_tones)
        shares.append(on_tones / sum(sounding.activity))
    return sum(shares) / max(len(shares), 1)


def _fits_score(path: Path, starts: dict, notes: list[Note]) -> bool:
    """Whether the analysis fits the notes clearly better than with shifted bars."""
    def share(shift: int) -> float:
        return _chord_tone_share(_chords(path, {bar: t + shift for bar, t in starts.items()}), notes)

    return share(0) >= max(share(shift) for shift in FIT_SHIFTS) + FIT_MARGIN


def _active(chords: list[tuple], onsets: list[Fraction], time: Fraction) -> tuple | None:
    index = bisect_right(onsets, time) - 1
    if index >= 0 and chords[index][1] > time:
        return chords[index]
    return None


def _positions(pair: dict) -> dict:
    """Aligned positions with sounding notes, or the reason the pair is excluded."""
    try:
        if "score" in pair:
            starts, notes, local = _score_timeline(pair["score"])
    except (Music21Exception, IndexError, ValueError):
        return {"excluded": "music21 cannot read the score"}
    try:
        if "score" not in pair:
            starts, notes, local = _dcml_timeline(pair["dataset"], pair["piece"])
    except ValueError:
        return {"excluded": "harmony reader rejects the DCML table"}
    try:
        first, second = _chords(pair["first"], starts), _chords(pair["other"], starts)
    except Music21Exception:
        return {"excluded": "music21 cannot read the analysis"}
    # The first analysis may restate a held chord in each bar; the reference does not.
    changes = [now for before, now in zip([None] + first, first) if before is None or before[2:] != now[2:]]
    if not changes:
        return {"excluded": "no chords in the bars of the note tables"}
    aligned = sum(chord[0] in local for chord in changes) / len(changes)
    if aligned < MIN_ALIGNED:
        return {"excluded": "bar and beat do not match"}
    if "score" in pair and not _fits_score(pair["first"], starts, notes):
        return {"excluded": "chord tones fit shifted bars as well"}
    first_onsets, second_onsets = [c[0] for c in first], [c[0] for c in second]
    grid = sorted(set(first_onsets) | set(second_onsets))
    segments, chords = [], {}
    for index, time in enumerate(grid):
        one, two = _active(first, first_onsets, time), _active(second, second_onsets, time)
        if one is None or two is None:
            continue
        end = min([one[1], two[1]] + grid[index + 1:index + 2])
        segments.append(Harmony(time, end - time, 0, "", (), ""))
        chords[time] = (one, two)
    rows = []
    for sounding in chord_notes(notes, segments):
        one, two = chords[sounding.harmony.onset]
        rows.append({
            "activity": sounding.activity,
            "bass": sounding.bass,
            "root": one[2] != two[2],
            "pitch set": one[3] != two[3],
            "duration": float(sounding.harmony.duration),
        })
    if not rows or sum(row["root"] for row in rows) / len(rows) > MAX_ROOT_DISAGREEMENT:
        return {"excluded": "not the same music"}
    return {"aligned": aligned, "rows": rows}


def _nodes(rows: list[dict]) -> torch.Tensor:
    return torch.tensor([
        [(row["activity"][pitch], float(pitch == row["bass"])) for pitch in range(PITCH_CLASSES)]
        for row in rows
    ])


def _recogniser(fold: int, folds: list[dict], type_count: int, epochs: int) -> torch.nn.Module:
    torch.set_num_threads(1)
    others = [data for index, data in enumerate(folds) if index != fold]
    train = {
        "nodes": torch.cat([data["nodes"] for data in others]),
        "targets": torch.cat([data["targets"] for data in others]),
    }

    return recognition._fit(
        "tonnetz", RECOGNISER_STEPS, 1, train, folds[fold], type_count, epochs, True, 2
    )


def _entropy(network: torch.nn.Module, nodes: torch.Tensor) -> numpy.ndarray:
    with torch.no_grad():
        log_probabilities = torch.log_softmax(network(nodes), dim=1)
    return -(log_probabilities.exp() * log_probabilities).sum(dim=1).numpy()


def _interval(values: numpy.ndarray) -> list[float]:
    return [float(numpy.percentile(values, 2.5)), float(numpy.percentile(values, 97.5))]


def _evaluate(table: dict, units: list[numpy.ndarray], resamples: int) -> dict:
    """AUC of each score for each disagreement label, with movement-bootstrap intervals."""
    generator = numpy.random.default_rng(0)
    boots = {label: {score: [] for score in SCORES} for label in LABELS}
    for _ in range(resamples):
        chosen = generator.integers(len(units), size=len(units))
        rows = numpy.concatenate([units[unit] for unit in chosen])
        for label in LABELS:
            for score in SCORES:
                boots[label][score].append(auc(table[score][rows], table[label][rows]))

    result = {"positions": len(table["root"]), "movements": len(units)}
    for label in LABELS:
        truth = table[label]
        found = {"disagreement_rate": float(truth.mean())}
        boot = {score: numpy.array(values) for score, values in boots[label].items()}
        for score in SCORES:
            found[score] = {"auc": auc(table[score], truth), "interval": _interval(boot[score])}
        difference = found["tonnetz"]["auc"] - found["template"]["auc"]
        found["tonnetz - template"] = {
            "auc": difference, "interval": _interval(boot["tonnetz"] - boot["template"])
        }
        result[label] = found
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wir", type=Path, default=Path("data/raw/when-in-rome"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--folds", type=Path, default=Path("configs/folds-all-movements.toml"))
    parser.add_argument("--romantic-folds", type=Path, default=Path("configs/folds-romantic.toml"))
    parser.add_argument("--output", type=Path, required=True, help="New results directory.")
    parser.add_argument(
        "--epochs", type=int, default=recognition.EPOCHS, help="Recogniser epochs; 60 fixed."
    )
    parser.add_argument("--resamples", type=int, default=RESAMPLES, help="Bootstrap; 2000 fixed.")
    parser.add_argument("--jobs", type=int, default=4, help="Parallel processes.")
    args = parser.parse_args()

    try:
        args.output.mkdir(parents=True, exist_ok=False)
        held_out = set(load_fold_plan(args.romantic_folds).test_pieces)
        pairs, excluded = _pairs(args.wir, args.raw, held_out)
        score_pairs, score_excluded = _score_pairs(args.wir, args.raw)
        pairs, excluded = pairs + score_pairs, excluded | score_excluded
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            found = list(pool.map(_positions, pairs))
        kept = []
        for pair, result in zip(pairs, found, strict=True):
            if "excluded" in result:
                _exclude(excluded, pair, result["excluded"])
            else:
                kept.append(pair | result)

        plan = load_fold_plan(args.folds)
        mozart = args.raw / "dcml-mozart"
        folds = [recognition._examples(mozart, fold, plan.chord_types) for fold in plan.folds]
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            networks = list(pool.map(
                _recogniser, range(len(folds)), [folds] * len(folds),
                [len(plan.chord_types)] * len(folds), [args.epochs] * len(folds),
            ))
        fold_of = {piece: index for index, fold in enumerate(plan.folds) for piece in fold}
        unseen = [p["piece"] for p in kept if p["pair"] == "Mozart DCML~DT" and p["piece"] not in fold_of]
        if unseen:
            raise ValueError(f"Mozart movements missing from {args.folds}: {unseen}")
        for pair in kept:
            nodes = _nodes(pair["rows"])
            if pair["piece"] in fold_of:
                pair["entropy"] = _entropy(networks[fold_of[pair["piece"]]], nodes)
            else:
                pair["entropy"] = numpy.mean([_entropy(network, nodes) for network in networks], axis=0)

        groups = GROUPS | {name: (name,) for name in sorted({p["pair"] for p in kept})}
        report = {
            "hypothesis": __doc__.split("Hypothesis: ")[1].split("\n\n")[0].strip(),
            "follow_up": __doc__.split("Follow-up, ")[1].strip(),
            "excluded": excluded,
            "pairs": [
                {key: pair[key] for key in ("pair", "piece", "aligned")}
                | {"positions": len(pair["rows"])}
                for pair in kept
            ],
            "groups": {},
        }
        for group, names in groups.items():
            members = [pair for pair in kept if pair["pair"] in names]
            if not members and group != "main":
                continue
            rows = [row for pair in members for row in pair["rows"]]
            table = {
                "tonnetz": numpy.array([tonnetz_ambiguity(row["activity"]) for row in rows]),
                "template": numpy.array([template_ambiguity(row["activity"]) for row in rows]),
                "entropy": numpy.concatenate([pair["entropy"] for pair in members]),
                "notes": numpy.array([sum(share > 0 for share in row["activity"]) for row in rows]),
                "duration": numpy.array([row["duration"] for row in rows]),
            } | {label: numpy.array([row[label] for row in rows]) for label in LABELS}
            movements = sorted({pair["movement"] for pair in members})
            offsets = numpy.cumsum([0] + [len(pair["rows"]) for pair in members])
            units = [numpy.concatenate([
                numpy.arange(offsets[i], offsets[i + 1])
                for i, pair in enumerate(members) if pair["movement"] == movement
            ]) for movement in movements]
            report["groups"][group] = {"pairs": len(members), **_evaluate(table, units, args.resamples)}
        save_json(report, args.output / "summary.json")
    except (OSError, ValueError, KeyError) as error:
        parser.error(error_message(error))

    for group, values in report["groups"].items():
        print(f"{group:22} pairs {values['pairs']:3}  positions {values['positions']:6}")
        for label in LABELS:
            found = values[label]
            cells = "  ".join(
                f"{name} {found[name]['auc']:.3f} [{found[name]['interval'][0]:.3f}, "
                f"{found[name]['interval'][1]:.3f}]"
                for name in (*SCORES, "tonnetz - template")
            )
            print(f"  {label:9} rate {found['disagreement_rate']:.3f}  {cells}")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
