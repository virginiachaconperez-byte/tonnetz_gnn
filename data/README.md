# Data

The pilot uses [The Annotated Mozart Sonatas](https://github.com/DCMLab/mozart_piano_sonatas)
from DCML, starting with the first movement of Sonata K. 279 (`K279-1`).
Dataset files are downloaded separately and kept out of Git.

## Download

From the project root, download the revision selected for the pilot:

```sh
git clone --depth 1 https://github.com/DCMLab/mozart_piano_sonatas.git data/raw/dcml-mozart
git -C data/raw/dcml-mozart fetch --depth 1 origin 5337257a5318711e6302cfe85c3f1a6ade3c6271
git -C data/raw/dcml-mozart checkout --detach 5337257a5318711e6302cfe85c3f1a6ade3c6271
git -C data/raw/dcml-mozart rev-parse HEAD
```

The last command should print `5337257a5318711e6302cfe85c3f1a6ade3c6271`.
If the source is already downloaded, skip the clone command.

The chord-move comparison also uses the DCML
[Romantic piano corpus](https://github.com/DCMLab/romantic_piano_corpus),
whose subcorpora are Git submodules:

```sh
git clone --depth 1 --recurse-submodules --shallow-submodules https://github.com/DCMLab/romantic_piano_corpus.git data/raw/dcml-romantic
git -C data/raw/dcml-romantic rev-parse HEAD
```

The analysis used revision `824295f02bb8ffe25737bfba3cf5830d02152770`.

The history analysis uses the DCML
[Distant Listening Corpus](https://github.com/DCMLab/distant_listening_corpus),
about 3.3 GB. Its submodules are listed with SSH addresses, so fetch them over
HTTPS:

```sh
git clone --depth 1 https://github.com/DCMLab/distant_listening_corpus.git data/raw/dcml-distant-listening
git -C data/raw/dcml-distant-listening -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --depth 1
```

The analysis used revision `12be0d3ff7c6e0ef67c7d4e8e44541e5f288f39d`. All
three corpora are licensed CC BY-NC-SA 4.0.

## Files and storage

| Location | Contents |
|---|---|
| `data/raw/dcml-mozart/` | Downloaded corpus, including its original documentation and licence. |
| `data/raw/dcml-romantic/` | Romantic piano corpus. |
| `data/raw/dcml-distant-listening/` | Distant Listening Corpus, used for the history analysis. |
| `data/processed/` | Generated input representations. |

Both locations are ignored by Git. The first piece uses these files inside
`data/raw/dcml-mozart/`:

- `notes/K279-1.notes.tsv`
- `harmonies/K279-1.harmonies.tsv`
- `measures/K279-1.measures.tsv`

Use `harmonies/` for the reference chord labels. When preparing the data:

- Interpret chord labels using their musical key; they are not absolute note numbers.
- Keep note and harmony tables consistent when handling repeated sections.
- Keep the actual notes separate from the reference chords. Grace notes and tied
  notes are represented using the timing convention below.

## Prepared representation

`scripts/prepare_data.py` uses the dataset path and piece in the experiment
configuration. Relative dataset paths are resolved from the working directory.
It reads the note and harmony tables and saves a JSON file in `data/processed/`.
The note reader keeps the table's row order and reads onset and duration as
exact fractions in quarter-note units. It preserves grace notes and tie markers.

Prepared states are ordered by score time, with a boundary at each note start
or end. Each has an onset, duration and twelve binary node values, from C to B.
Notes are active from their onset up to, but not including, their end.
Overlapping notes in the same pitch class keep that node active until all have
ended. Tied segments meeting at a boundary remain continuously active.

Zero-duration notes, including grace notes, are grouped by onset in snapshots
with duration 0. These snapshots include the sustained notes active at that
position and come before any positive-duration state at the same onset.
Their timing follows the table; no performance duration or order within a group
is inferred.

The timeline starts at score position 0 and ends at the last note end, including
zero-duration notes. Rests inside this span have all nodes inactive. Repeats
are not unfolded. Notes inside first endings are skipped, as in the harmony
tables, because the corpus's `quarterbeats` timeline follows only the final
endings.

## Reference chords and prediction examples

The harmony reader converts roots and chord tones from their local-key fifths
encoding to absolute pitch classes. It retains the reference type, altered and
added tones, and original label. Phrase and cadence markers with duration 0
and no chord, such as `{` or `|HC`, are skipped; the cadence belongs to the
chord already sounding. Chords inside first endings are skipped because the
corpus's `quarterbeats` timeline follows only the final endings. Chord
intervals must be continuous and ordered.

Each example asks which chord is about to start, using notes observed before
its reference onset.
Consecutive annotations with the same root, type and pitch content are treated
as one chord, so an inversion-only annotation does not create a prediction.
A change of pitch content alone, such as a suspension resolving (`V(64)` to
`V`), does create one. Its target then has the same root and type as the
previous chord: 332 of the 4,648 validation targets (7.1%) across the 17
first movements in `configs/folds.toml`.

Chord durations come from the decimal `duration_qb` column, which stores
values such as 2/3 as `0.6666666666666643`. The harmony reader rounds each one
to the nearest fraction with a denominator of at most 10,000, so chords stay
contiguous; exact decimals such as `0.5` are unchanged. Note durations are
still read exactly, so a triplet note can end slightly before the next onset
and leave a silent state about 1e-17 quarter notes long. This affects note
inputs only.
An initial chord at score position 0 has no preceding context and produces no
example.

Each example stores up to `context_length` preceding Tonnetz states and the
index of its target in the separate reference-chord list. A state crossing the
prediction time is clipped there; snapshots at the target onset are excluded.
Only the example's note context is model input. Harmony labels and key
information are used to construct the targets.

The change times come from the reference annotations. This preparation does
not train a model to detect when a chord changes. Onsets and durations are
stored as fraction strings to preserve their exact values.

## Baseline dataset

`scripts/prepare_dataset.py` prepares the pieces in `configs/baseline.toml`.
The initial experiment uses these splits:

| Split | Pieces | Examples |
|---|---|---:|
| Training | K279-1, K280-1, K281-1 | 644 |
| Validation | K283-1 | 294 |
| Test | K284-1 | 318 |

All movements of a sonata must stay in the same split. The configuration
validator rejects overlapping sonatas.

The classifier predicts the absolute root and the exported `chord_type`.
Its vocabulary combines twelve roots with the eight configured chord types.
Altered and added tones remain in the reference records; they do not create
extra classes in this baseline. All test examples count in the metrics,
including root-and-type combinations absent from training. Their count is
reported separately.

With `input_representation = "notes"`, the GRU receives note activity and
duration. Chord labels, key information and absolute score positions are
excluded from its inputs. Sequence lengths keep padding out of the recurrent
computation; zero-duration snapshots remain real input steps.

`configs/chord-baseline.toml` sets `input_representation = "chords"`. Each
example contains up to eight completed earlier chords, merging consecutive
annotations with identical roots, types and pitch content and adding their
durations. The initial chord has no preceding chord context.

The chord GRU receives twelve tone-activity values, twelve values marking the
root, eight values identifying the configured type, and duration. Root and
type are retained explicitly because a note set alone can lose distinctions
between chord labels. Key labels and absolute score positions are excluded.
Preparation requires only the harmony tables in this mode. These inputs
assume the earlier harmony is known; the target chord is never included.

The two pilot modes use the same prediction times and targets, but eight
chords and eight note states span different amounts of music.

## Training transposition

`transpose_training = true` is available for chord inputs. Training creates
copies shifted by 0 through 11 semitones, moving the input chord tones, input
roots and target roots by the same amount modulo twelve. Chord types,
durations, sequence lengths and padding are preserved.

The 644 source examples become 7,728 related training examples. The prepared
JSON and original corpus files remain unchanged. The GRU and chord-transition
reference both use the expanded training set; validation and test examples
are never expanded. The setting changes training, so an existing chord
dataset can be reused. It fills gaps between roots but cannot introduce a
chord type absent from the source training examples.

## Inputs to the node encoders

The Tonnetz and independent-node models use the same chord inputs as the
chord GRU. Tone activity and the root marker become two features at each
of the twelve nodes. Chord type and duration are passed separately to the
GRU. Node representations stay in pitch order; they are not averaged into
a single graph vector. The models still predict an absolute root and type.

## Licence and attribution

The dataset uses [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
Its terms include attribution,
non-commercial use, and share-alike conditions for redistributed adaptations
and are separate from the project's code licence. Retain the source licence
and cite:

Hentschel, Neuwirth, and Rohrmeier (2021), *The Annotated Mozart Sonatas: Score,
Harmony, and Cadence*. [DOI: 10.5334/tismir.63](https://transactions.ismir.net/articles/10.5334/tismir.63).
