# Tonnetz GNN

A project studying whether harmonic relationships represented by the Tonnetz
can improve next-chord prediction with graph neural networks. It also evaluates
explanations of the model's predictions.

The project prepares next-chord examples from annotated scores. GRU baselines
can use earlier notes or earlier chord labels. The Tonnetz GNN + GRU and its
control without communication between nodes use earlier chord labels.
Explanations attribute each prediction to the tones of the earlier chords and
are measured for faithfulness, stability and complexity. Further experiments
recognise chords and detect chord changes from the notes themselves, and a
local 3D explorer shows the Tonnetz, its dual and the models' explanations.

## Installation

Requires Git and Python 3.12.

Clone the repository:

```sh
git clone https://github.com/virginiachaconperez-byte/tonnetz_gnn.git TonnetzGNN
cd TonnetzGNN
```

On macOS or Linux:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -c "import tonnetz_gnn; print(tonnetz_gnn.__file__)"
```

On Windows, using PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -c "import tonnetz_gnn; print(tonnetz_gnn.__file__)"
```

The last command should print the path to `src/tonnetz_gnn/__init__.py`.

## Configuration

`configs/pilot.toml` records the dataset location, piece, seed and context length.
Context length sets the maximum number of preceding states in each prediction
example. Its example value is provisional for the first experiments.

From the project root, after installation, on macOS or Linux:

```sh
python scripts/validate_config.py --config configs/pilot.toml --output outputs/pilot/config.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/validate_config.py --config configs/pilot.toml --output outputs/pilot/config.json
```

This validates the settings and saves a JSON snapshot. Existing snapshots are
not overwritten; use a new output filename for another run.

## Note inspection

Download the pilot dataset using the [dataset instructions](data/README.md),
then read the first piece's notes and timing.

On macOS or Linux:

```sh
python scripts/inspect_notes.py --notes data/raw/dcml-mozart/notes/K279-1.notes.tsv
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/inspect_notes.py --notes data/raw/dcml-mozart/notes/K279-1.notes.tsv
```

The command reports note counts and score timing.

## Data preparation

After downloading the dataset, prepare the piece selected in `configs/pilot.toml`.

On macOS or Linux:

```sh
python scripts/prepare_data.py --config configs/pilot.toml --output data/processed/K279-1-aligned.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_data.py --config configs/pilot.toml --output data/processed/K279-1-aligned.json
```

The JSON contains the configuration, Tonnetz graph, note states, reference
chords and prediction examples. Each example uses only states before a reference
chord change. The dataset supplies the change times; the task predicts the chord.
Grace notes retain duration 0. See [representation details](data/README.md)
for the timing and target conventions. Source files are unchanged, and an
existing output is not overwritten.

## Baseline experiment

`configs/baseline.toml` selects five sonatas, the chord vocabulary and the GRU
settings. Training, validation and test pieces come from different sonatas.
The baseline uses twelve note-activity values and duration per state.

On macOS or Linux, after installation and dataset download:

```sh
python scripts/prepare_dataset.py --config configs/baseline.toml --output data/processed/baseline.json
python scripts/train.py --config configs/baseline.toml --dataset data/processed/baseline.json --output outputs/gru-baseline
python scripts/evaluate.py --checkpoint outputs/gru-baseline/checkpoint.pt --dataset data/processed/baseline.json --output outputs/gru-baseline/evaluation.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_dataset.py --config configs/baseline.toml --output data/processed/baseline.json
.\.venv\Scripts\python.exe scripts/train.py --config configs/baseline.toml --dataset data/processed/baseline.json --output outputs/gru-baseline
.\.venv\Scripts\python.exe scripts/evaluate.py --checkpoint outputs/gru-baseline/checkpoint.pt --dataset data/processed/baseline.json --output outputs/gru-baseline/evaluation.json
```

Training uses only the training pieces and selects a checkpoint by validation
log loss. Evaluation measures joint root-and-type accuracy, top-3 accuracy and
log loss on the test pieces, with a training-frequency reference.

The run directory contains `checkpoint.pt`, `training.json` and
`evaluation.json`. These record the configuration, seed, Python and PyTorch
versions, dataset checksum and results. Use a new output directory for another
run; existing results are protected. Fixed seeds are checked for repeatability
in the same environment.

### Chord inputs

`configs/chord-baseline.toml` uses up to eight earlier chords from the same
sonatas. Each input chord includes its tones, root, type and duration; the
target chord is excluded. This mode reads only the harmony tables.

On macOS or Linux:

```sh
python scripts/prepare_dataset.py --config configs/chord-baseline.toml --output data/processed/chord-baseline.json
python scripts/train.py --config configs/chord-baseline.toml --dataset data/processed/chord-baseline.json --output outputs/chord-gru-baseline
python scripts/evaluate.py --checkpoint outputs/chord-gru-baseline/checkpoint.pt --dataset data/processed/chord-baseline.json --split validation --output outputs/chord-gru-baseline/validation.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_dataset.py --config configs/chord-baseline.toml --output data/processed/chord-baseline.json
.\.venv\Scripts\python.exe scripts/train.py --config configs/chord-baseline.toml --dataset data/processed/chord-baseline.json --output outputs/chord-gru-baseline
.\.venv\Scripts\python.exe scripts/evaluate.py --checkpoint outputs/chord-gru-baseline/checkpoint.pt --dataset data/processed/chord-baseline.json --split validation --output outputs/chord-gru-baseline/validation.json
```

Evaluation also reports a chord-transition reference, fitted by counting
previous-chord/next-chord pairs in the training examples. It falls back to the
training frequencies for previous chords absent from those pairs.

Eight chords usually cover more musical time than eight note states. These
initial runs explore two tasks; they do not isolate the effect of input
representation. The chord mode assumes earlier chords have already been
identified.

### Training transposition

`configs/chord-transposed.toml` trains on twelve shifted copies of each
training example. Chord tones, roots and answers move together; types and
durations stay the same. Validation and test inputs keep their original keys.
The batch size increases from 32 to 384 so both chord runs make 420 model
updates over 20 epochs.

Reuse the chord dataset prepared above. On macOS or Linux:

```sh
python scripts/train.py --config configs/chord-transposed.toml --dataset data/processed/chord-baseline.json --output outputs/chord-gru-transposed
python scripts/evaluate.py --checkpoint outputs/chord-gru-transposed/checkpoint.pt --dataset data/processed/chord-baseline.json --split validation --output outputs/chord-gru-transposed/validation.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/train.py --config configs/chord-transposed.toml --dataset data/processed/chord-baseline.json --output outputs/chord-gru-transposed
.\.venv\Scripts\python.exe scripts/evaluate.py --checkpoint outputs/chord-gru-transposed/checkpoint.pt --dataset data/processed/chord-baseline.json --split validation --output outputs/chord-gru-transposed/validation.json
```

Use validation results when comparing training settings. Test evaluation is
available with `--split test`, which is also the default. Training records
the source example count, shifted example count and number of model updates.
The shifted copies share their source music; they are not independent pieces.

### Tonnetz comparison

`configs/tonnetz-gru.toml` adds one layer that combines each note node's
features with the mean of its Tonnetz neighbours. `configs/node-gru.toml`
uses the same layers with each node reading only itself. Both keep the
node positions from C to B, and pass chord type and duration to the GRU.
They reuse the chord dataset and transposed training settings above.

On macOS or Linux:

```sh
for run_name in tonnetz-gru node-gru; do
    python scripts/train.py --config "configs/$run_name.toml" --dataset data/processed/chord-baseline.json --output "outputs/$run_name"
    python scripts/evaluate.py --checkpoint "outputs/$run_name/checkpoint.pt" --dataset data/processed/chord-baseline.json --split validation --output "outputs/$run_name/validation.json"
done
```

On Windows, using PowerShell:

```powershell
foreach ($runName in @("tonnetz-gru", "node-gru")) {
    .\.venv\Scripts\python.exe scripts/train.py --config "configs/$runName.toml" --dataset data/processed/chord-baseline.json --output "outputs/$runName"
    .\.venv\Scripts\python.exe scripts/evaluate.py --checkpoint "outputs/$runName/checkpoint.pt" --dataset data/processed/chord-baseline.json --split validation --output "outputs/$runName/validation.json"
}
```

The two encoders have the same parameter count. Their difference is the
aggregation matrix. Compare their validation reports with
`outputs/chord-gru-transposed/validation.json`; the plain GRU has fewer
parameters. Each run records its architecture and parameter count.

### Seed comparison

`scripts/compare_seeds.py` trains the direct GRU, Tonnetz GNN + GRU and
independent-node GRU with seeds 1, 2, 3, 4 and 5. These seeds were fixed
before the first multi-seed run; seed 42 is excluded because its validation
results were already inspected. Only the seed changes. The script evaluates
each run on the validation piece only.

On macOS or Linux:

```sh
python scripts/compare_seeds.py --dataset data/processed/chord-baseline.json --output outputs/seed-comparison
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/compare_seeds.py --dataset data/processed/chord-baseline.json --output outputs/seed-comparison
```

Each run is saved in `<output>/<config>/seed-<n>/` with `checkpoint.pt`,
`training.json` and `validation.json`. `summary.json` lists per-seed values,
means and sample standard deviations for accuracy, top-3 accuracy and log
loss, together with the per-seed Tonnetz-minus-independent-node differences.
`--epochs` overrides the epoch count of all three configs; nothing else
changes. Twenty epochs ended with most runs still improving, so the same
seeds were repeated with 60 epochs (1,260 updates), a value fixed before
those runs. On macOS or Linux:

```sh
python scripts/compare_seeds.py --dataset data/processed/chord-baseline.json --output outputs/seed-comparison-60-epochs --epochs 60
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/compare_seeds.py --dataset data/processed/chord-baseline.json --output outputs/seed-comparison-60-epochs --epochs 60
```

Five seeds on one validation movement test sensitivity to initialization
and batch order; they do not show generalization to other music.

### Cross-validation across sonatas

`configs/folds.toml` divides the first movements of the 17 sonatas other
than K284 into five folds. The sonatas are listed in catalogue order and
dealt round-robin; the plan was fixed before the first run. Each fold is held
out once for validation while the other four train the models. The plan also
extends the chord types with every type found in these movements. K284-1 is
prepared as the test split but is not evaluated.

On macOS or Linux:

```sh
python scripts/compare_seeds.py --folds configs/folds.toml --output outputs/cross-validation-60-epochs --epochs 60
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/compare_seeds.py --folds configs/folds.toml --output outputs/cross-validation-60-epochs --epochs 60
```

The script prepares `fold-<n>/dataset.json` for each fold and trains all
three models with the same five seeds. Each fold has its own `summary.json`.
The top-level `summary.json` averages the seeds within each fold, then
reports means and standard deviations across the five folds. Checkpoints are
still selected on the held-out fold, so its scores may be slightly optimistic.

`configs/folds-all-movements.toml` keeps the same five groups of sonatas but
includes all three movements of each, 51 movements in total. All three K284
movements are kept out as the test split. On macOS or Linux:

```sh
python scripts/compare_seeds.py --folds configs/folds-all-movements.toml --output outputs/cross-validation-all-movements --epochs 60
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/compare_seeds.py --folds configs/folds-all-movements.toml --output outputs/cross-validation-all-movements --epochs 60
```

A change of pitch content alone, such as a suspension resolving, can keep the
previous chord's root and type, so copying the previous chord already scores.
Each chord-input evaluation therefore also reports `label_changes`: metrics on
only the targets whose root or type differs from the previous chord. The seed
summaries include its accuracy as `change_accuracy`.

`--jobs N` trains N folds in parallel processes. Every run seeds itself and
uses one thread, so the results match a sequential run exactly.

### Equivariant model and graph comparison

`configs/equivariant.toml` uses a model that is equivariant to
transposition: shifting the input shifts the predicted roots by the same
amount, so it trains without transposed copies. Every pitch class runs the
same encoder and the same GRU, the pitch classes exchange information only
along a graph, and each one scores itself as the root of every chord type.
`graph_intervals` lists the semitone steps that join pitch classes; `[3, 4,
5]` is the Tonnetz, because five semitones up is also a fifth down.

`configs/graphs.toml` lists 13 graphs, fixed before the first run: the ten
graphs that join each pitch class to six others by three of the steps 1 to
5, fifths only, no connections and full connections. `--graphs` trains the
equivariant model once per graph. On macOS or Linux:

```sh
python scripts/compare_seeds.py --folds configs/folds-all-movements.toml --graphs configs/graphs.toml --output outputs/graphs-all-movements --epochs 60 --jobs 5
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/compare_seeds.py --folds configs/folds-all-movements.toml --graphs configs/graphs.toml --output outputs/graphs-all-movements --epochs 60 --jobs 5
```

### Less training data

`--train-sonatas N` trains each fold on all movements of only the first N
other sonatas in catalogue order; validation keeps the whole held-out fold.
`--models` names the configs to compare and pairs the first two. The
low-data runs use 1, 2, 4 and 8 sonatas. On macOS or Linux:

```sh
for count in 1 2 4 8; do
    python scripts/compare_seeds.py --folds configs/folds-all-movements.toml --models equivariant,equivariant-none,chord-transposed,chord-baseline,tonnetz-gru,node-gru --train-sonatas $count --output outputs/low-data/sonatas-$count --epochs 60 --jobs 5
done
```

On Windows, using PowerShell:

```powershell
foreach ($count in 1, 2, 4, 8) {
    .\.venv\Scripts\python.exe scripts/compare_seeds.py --folds configs/folds-all-movements.toml --models equivariant,equivariant-none,chord-transposed,chord-baseline,tonnetz-gru,node-gru --train-sonatas $count --output "outputs/low-data/sonatas-$count" --epochs 60 --jobs 5
}
```

### Chord changes on the Tonnetz

`scripts/tonnetz_moves.py` counts how often chord changes are single
Tonnetz steps: PLR moves between major and minor triads, changes between
chords with two common tones, and root steps by a third or a fifth. It
compares these shares with 200 shuffles of each piece's chord order, which
keep the chords and break their sequence. On macOS or Linux:

```sh
python scripts/tonnetz_moves.py --corpus data/raw/dcml-mozart/harmonies --exclude "^K284-" --output outputs/tonnetz-moves/mozart.json
python scripts/tonnetz_moves.py --corpus data/raw/dcml-romantic --output outputs/tonnetz-moves/romantic.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/tonnetz_moves.py --corpus data/raw/dcml-mozart/harmonies --exclude "^K284-" --output outputs/tonnetz-moves/mozart.json
.\.venv\Scripts\python.exe scripts/tonnetz_moves.py --corpus data/raw/dcml-romantic --output outputs/tonnetz-moves/romantic.json
```

Pieces that the harmony reader rejects are listed in the output.

### Romantic piano corpus

`configs/folds-romantic.toml` cross-validates the DCML Romantic piano corpus
(see the [dataset instructions](data/README.md)): 261 usable pieces from 214
works, dealt round-robin into six groups after sorting subcorpora and works by
name. Groups 1-5 are the folds; group 6 is the test split and is not
evaluated. Pieces are named with their subcorpus, as in
`chopin_mazurkas/BI16-1`. Twenty epochs keep the number of updates close to
the 60-epoch Mozart runs. `configs/graphs-romantic.toml` repeats the graph
comparison with five graphs. On macOS or Linux:

```sh
python scripts/compare_seeds.py --folds configs/folds-romantic.toml --output outputs/cross-validation-romantic --epochs 20 --jobs 5
python scripts/compare_seeds.py --folds configs/folds-romantic.toml --graphs configs/graphs-romantic.toml --output outputs/graphs-romantic --epochs 20 --jobs 5
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/compare_seeds.py --folds configs/folds-romantic.toml --output outputs/cross-validation-romantic --epochs 20 --jobs 5
.\.venv\Scripts\python.exe scripts/compare_seeds.py --folds configs/folds-romantic.toml --graphs configs/graphs-romantic.toml --output outputs/graphs-romantic --epochs 20 --jobs 5
```

Most of the three original models still improved at epoch 20, so their
Romantic scores are a lower bound.

### Tonnetz steps across music history

`scripts/tonnetz_history.py` runs the chord-change measures per composer of
the DCML Distant Listening Corpus and relates each composer's excess over
shuffled order to the median composition year of their dated pieces. Only
composers with at least 100 changes between triads enter the rank
correlation. On macOS or Linux:

```sh
python scripts/tonnetz_history.py --metadata data/raw/dcml-distant-listening/distant_listening_corpus.metadata.tsv --exclude "^mozart_piano_sonatas/K284-" --output outputs/tonnetz-moves/history.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/tonnetz_history.py --metadata data/raw/dcml-distant-listening/distant_listening_corpus.metadata.tsv --exclude "^mozart_piano_sonatas/K284-" --output outputs/tonnetz-moves/history.json
```

Tables the harmony reader rejects, and metadata rows without annotations, are
listed in the output.

### Errors on the dual Tonnetz

The dual Tonnetz joins the 24 major and minor triads by P, R and L moves.
`scripts/error_distances.py` reads saved `validation.json` predictions and
classifies each wrong one: same triad with a different seventh, a number of
PLR moves away, or involving a chord with no major or minor triad. It also
reports how far wrong roots are on the circle of fifths. On macOS or Linux:

```sh
python scripts/error_distances.py --runs outputs/graphs-all-movements --output outputs/error-distances/graphs-all-movements.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/error_distances.py --runs outputs/graphs-all-movements --output outputs/error-distances/graphs-all-movements.json
```

## Explanations

`scripts/explain.py` explains the validation predictions of every checkpoint
from the cross-validation run. Each explanation gives one score to every
sounding tone of every earlier chord, combining its tone and root flags. A
root replaced by a non-chord tone, as in `I6(2)`, also gets a score because
the model still receives its root flag; "tones" below include these. The
scores come from integrated gradients of the predicted chord's log
probability, using 256 steps from a baseline that silences all tones and roots
but keeps chord types and durations. Their sum matches the change in log
probability; `completeness_error` records the gap.

Faithfulness compares the top 20% of tones with five random selections of
the same size. `fidelity_plus` is the probability of the predicted chord lost
when those tones are silenced, and `fidelity_minus` is the probability lost
when only they are kept. A faithful explanation has higher `fidelity_plus` and
lower `fidelity_minus` than the random selections.

Complexity is the number and share of tones needed to cover 80% of the total
absolute attribution.

Stability transposes the input up one semitone. When the prediction moves up a
semitone too, the original explanation is shifted and compared with the new
one by rank correlation. `transposition_consistency` is the share of
predictions that move with the input.

On macOS or Linux:

```sh
python scripts/explain.py --runs outputs/cross-validation-60-epochs --output outputs/explanations-cross-validation-roots
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/explain.py --runs outputs/cross-validation-60-epochs --output outputs/explanations-cross-validation-roots
```

Each run's `explanations.json` records the settings and mean measures over
its validation examples. `summary.json` averages seeds within each fold, then
reports means and standard deviations across folds, with the paired
Tonnetz-minus-independent-node differences.

`scripts/plot_explanation.py` draws one prediction's explanations for the
three models as a TikZ figure for the report. The example is chosen by a fixed
rule: in fold 5 with seed 1, the first K283-1 validation example with eight
earlier chords that all three models predict correctly. Blue tones favor the
predicted chord and red tones count against it; each panel is scaled by its
largest absolute score. On macOS or Linux:

```sh
python scripts/plot_explanation.py --runs outputs/cross-validation-60-epochs --output report/figures/explanation-example.tex
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/plot_explanation.py --runs outputs/cross-validation-60-epochs --output report/figures/explanation-example.tex
```

The script refuses to replace an existing figure; delete it first to redraw.

### More explanation checks

Each script reads trained runs and writes one JSON file:

- `scripts/sanity_check.py` re-initialises the weights, all at once and one
  layer at a time, and measures how much the explanations still agree with
  those of the trained model.
- `scripts/edge_ablation.py` evaluates trained equivariant Tonnetz models with
  one edge type removed (fifths, major thirds or minor thirds).
- `scripts/theory_check.py` takes correctly predicted dominant-seventh
  resolutions (G7 to C) and measures the share of the dominant's attribution
  on its leading tone and seventh.
- `scripts/probe_key.py` trains a linear probe on hidden states to read the
  annotated local key, against random weights and the last chord alone.
- `scripts/compare_explainers.py` compares integrated gradients with gradient
  times input and occlusion: agreement and fidelity.
- `scripts/f_fidelity.py` fine-tunes a copy of each model on randomly silenced
  inputs and measures fidelity again with it, a simplified F-Fidelity.

For example, on macOS or Linux:

```sh
python scripts/theory_check.py --runs outputs/cross-validation-all-movements --models chord-transposed,tonnetz-gru,node-gru --output outputs/explainability/theory-mozart.json
python scripts/probe_key.py --runs outputs/cross-validation-all-movements --models chord-transposed,tonnetz-gru,node-gru --output outputs/explainability/key-probe-mozart.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/theory_check.py --runs outputs/cross-validation-all-movements --models chord-transposed,tonnetz-gru,node-gru --output outputs/explainability/theory-mozart.json
.\.venv\Scripts\python.exe scripts/probe_key.py --runs outputs/cross-validation-all-movements --models chord-transposed,tonnetz-gru,node-gru --output outputs/explainability/key-probe-mozart.json
```

## Experiments from notes

### Chord recognition

`scripts/recognition.py` recognises each labelled chord from the notes that
sound during it: the share of the chord's duration each pitch class sounds,
and the lowest note. It compares a small network on that profile, the same on
the six-value tonal centroid, and equivariant graph models. The script
docstring records the hypotheses fixed before each run. `--directional` gives
each graph step its own weights, `--graphs` compares the ten graphs with six
neighbours, and `--layers` sets the number of graph layers. Every model is
also scored with one chord tone removed, with one non-chord tone added, and on
the Romantic corpus after training on Mozart. On macOS or Linux:

```sh
python scripts/recognition.py --output outputs/recognition
python scripts/recognition.py --directional --output outputs/recognition-directional
python scripts/recognition.py --directional --graphs configs/graphs.toml --output outputs/recognition-six-neighbours
python scripts/recognition.py --directional --graphs configs/graphs.toml --layers 1 --output outputs/recognition-one-layer
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/recognition.py --output outputs/recognition
.\.venv\Scripts\python.exe scripts/recognition.py --directional --output outputs/recognition-directional
.\.venv\Scripts\python.exe scripts/recognition.py --directional --graphs configs/graphs.toml --output outputs/recognition-six-neighbours
.\.venv\Scripts\python.exe scripts/recognition.py --directional --graphs configs/graphs.toml --layers 1 --output outputs/recognition-one-layer
```

### Chord-change detection

`scripts/harmonic_change.py` scores every point where the sounding notes
change by how far the notes of the window before it are from those after it,
as plain pitch-class profiles or as tonal centroids, and reports average
precision against the annotated chord changes. It takes about 40 minutes. On
macOS or Linux:

```sh
python scripts/harmonic_change.py --output outputs/harmonic-change/average-precision.json
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/harmonic_change.py --output outputs/harmonic-change/average-precision.json
```

## Tonnetz explorer

`explorer/` is a local web page that shows the pitch-class Tonnetz flat,
folding into a torus, on the torus and as its dual. Clicking a note or triad plays it. A piece's chords can be
stepped through with the three models' predictions and explanations, and a
chord-transition model can be trained in the browser with an optional Tonnetz
prior. Export the data, then serve the folder on this computer only. On macOS
or Linux:

```sh
python scripts/export_explorer.py --runs outputs/cross-validation-all-movements --pieces K545-1,K331-3 --output explorer/data/explorer.json
python -m http.server 8765 --bind 127.0.0.1 --directory explorer
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/export_explorer.py --runs outputs/cross-validation-all-movements --pieces K545-1,K331-3 --output explorer/data/explorer.json
.\.venv\Scripts\python.exe -m http.server 8765 --bind 127.0.0.1 --directory explorer
```

Then open http://127.0.0.1:8765. The page loads three.js from jsDelivr.
`explorer/data/` is derived from the CC BY-NC-SA corpus and stays out of Git.
The music logic has tests that run with Node:

```sh
node --test explorer/music.test.mjs
```

## Tests

From the project root, after installation, on macOS or Linux:

```sh
python -m unittest discover -s tests -v
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

GitHub Actions runs these tests on Windows with Python 3.12 after each push.
Results appear in the repository's **Actions** tab, where the workflow can
also be started manually.

## Repository structure

```text
TonnetzGNN/
├── README.md
├── .gitignore
├── .github/
│   └── workflows/
│       └── windows-tests.yml
├── .vscode/
│   └── settings.json
├── pyproject.toml
├── configs/
│   ├── baseline.toml
│   ├── chord-baseline.toml
│   ├── chord-transposed.toml
│   ├── equivariant-none.toml
│   ├── equivariant.toml
│   ├── folds-all-movements.toml
│   ├── folds-romantic.toml
│   ├── folds.toml
│   ├── graphs-romantic.toml
│   ├── graphs.toml
│   ├── node-gru.toml
│   ├── pilot.toml
│   └── tonnetz-gru.toml
├── scripts/
│   ├── compare_explainers.py
│   ├── compare_seeds.py
│   ├── edge_ablation.py
│   ├── error_distances.py
│   ├── evaluate.py
│   ├── explain.py
│   ├── export_explorer.py
│   ├── f_fidelity.py
│   ├── harmonic_change.py
│   ├── inspect_notes.py
│   ├── plot_explanation.py
│   ├── prepare_data.py
│   ├── prepare_dataset.py
│   ├── probe_key.py
│   ├── recognition.py
│   ├── sanity_check.py
│   ├── theory_check.py
│   ├── tonnetz_history.py
│   ├── tonnetz_moves.py
│   ├── train.py
│   └── validate_config.py
├── docs/
│   ├── proposal-en.md
│   └── proposal-es.md
├── src/
│   └── tonnetz_gnn/
│       ├── __init__.py
│       ├── artifacts.py
│       ├── cli.py
│       ├── config.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── alignment.py
│       │   ├── harmonies.py
│       │   ├── moves.py
│       │   ├── notes.py
│       │   ├── preparation.py
│       │   ├── recognition.py
│       │   ├── states.py
│       │   ├── tables.py
│       │   └── tonnetz.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   ├── baseline.py
│       │   ├── explanations.py
│       │   └── metrics.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── equivariant.py
│       │   ├── gru.py
│       │   ├── recognition.py
│       │   └── tonnetz.py
│       └── training/
│           ├── __init__.py
│           ├── baseline.py
│           └── data.py
├── tests/
│   ├── test_config.py
│   ├── test_explanations.py
│   ├── test_harmonies.py
│   ├── test_models.py
│   ├── test_notes.py
│   ├── test_prepare_data.py
│   ├── test_tonnetz.py
│   └── test_training.py
├── data/
│   └── README.md
├── explorer/
│   ├── app.js
│   ├── index.html
│   ├── music.js
│   └── music.test.mjs
├── outputs/
└── report/
    ├── README.md
    ├── main.tex
    ├── metadata.tex
    ├── references.bib
    ├── .latexmkrc
    ├── TeXiS/
    ├── frontmatter/
    ├── figures/
    └── sections/
```

## Data

The first pilot uses the DCML Annotated Mozart Sonatas corpus.
Dataset files are not included in this repository. See
[dataset instructions](data/README.md) for download steps, file locations,
and licensing information.

## Documentation

- [Project proposal in English](docs/proposal-en.md)
- [Project proposal in Spanish](docs/proposal-es.md)
- [Report sources and build instructions](report/README.md)

## License

A code license has not been selected. Dataset licensing is separate.
