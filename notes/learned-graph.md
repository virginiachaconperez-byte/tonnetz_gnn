# Learned graph: which semitone steps do the models need?

Branch `idea-learned-graph`. Instead of fixing a graph such as the Tonnetz, a
transposition-equivariant model gets all eleven step directions, each with a
learnable gate and an L1 penalty, and the gates that stay open show which
intervals it uses.

## Outcome in one paragraph

Every pre-registered test failed: H1a, H1b, and H1c in both tasks. At the main penalty (0.01) the
gates hardly separate in either task: every run keeps all eleven gates above
0.1, so no interval stands out. The stronger sensitivity penalty (0.1) does
separate them in chord recognition. In all six corpora and in all 5 of 5 folds
of each, the largest gate is the step of 10 semitones, the minor seventh above
the root. The thirds and the major sixth follow, and the fifth stays low. In
next-chord prediction no penalty produces a clear profile: the gates fall
together, and accuracy barely moves even with all of them near 0.1. Liszt and
Grieg do not keep more third gates than Mozart and Bach at the main penalty,
because every run keeps all four. At 0.1 they keep more in both tasks, but
that is the sensitivity check, not the test.

## Method

- Model (`src/tonnetz_gnn/models/gated.py`). Every pitch class reads the
  pitch classes 1-11 semitones up, each through its own weights. Each
  direction is multiplied by one gate in [0, 1], and the gates are shared by
  all layers. The gates start at 0.5 and are clipped to [0, 1] after every
  update. The loss is the batch-mean cross-entropy plus 0.01 times the sum of
  the gates. All weights are shared by the twelve pitch classes, so the
  models stay exactly equivariant to transposition (tested in
  `tests/test_gated.py`).
  - `GatedGraphRecognizer`: like `DirectionalGraphRecognizer`, with two
    layers of 16 units.
  - `GatedChordPredictor`: like `EquivariantChordPredictor`, with gated
    directional steps before and after the GRU (sizes from
    `configs/equivariant.toml`).
- Why the weights have a fixed size. A gate multiplied by free weights
  can shrink while the weights grow by the same factor. The model is then
  unchanged but the penalty is smaller, so the L1 term would measure nothing.
  Every self and step weight matrix is therefore rescaled to the Frobenius
  norm sqrt(outputs). This makes the gate the only thing that sets how
  strongly a direction contributes, relative to the pitch class itself. The
  chord-type, GRU and readout weights stay free. This is a small departure
  from the existing models. The argument is ours: we found no paper stating
  it for this exact case. The closest published discussion is van Laarhoven
  (2017) on scale invariance and weight decay.
- Tasks.
  - Chord recognition from the notes sounding during each chord, with the
    data code of `scripts/recognition.py` and clean inputs only.
  - Next-chord prediction from up to eight earlier chord labels, with the
    data code of `compare_seeds.py`.
- Corpora and folds.
  - Mozart: `configs/folds-all-movements.toml`. K284 is not evaluated.
  - From the Distant Listening Corpus: Bach (English and French suites and
    the solo works), the Beethoven sonatas, the Chopin mazurkas, Liszt's
    Pèlerinage and Grieg's Lyric Pieces. Their plans,
    `configs/folds-{bach,beethoven,chopin,liszt,grieg}.toml`, were written by
    `scripts/write_fold_plan.py` before any run. A work is the name before
    the last hyphen, or before the first underscore for Bach. Works are dealt
    round-robin into six groups: groups 1-5 are the folds and group 6 is a
    test split that is never evaluated.
  - Any work containing a test piece of `configs/folds-romantic.toml` goes
    to the test split, so the Romantic test group stays unevaluated.
  - Excluded: Bach BWV807/07 and Liszt 160.09 and 161.04 (the harmony reader
    rejects them), and three Bach movements whose names are not ASCII (for
    example `BourréeII`).
  - Resulting sizes: Bach 153 pieces in 25 works, Beethoven 64, Chopin 55,
    Liszt 17 (12 in the folds) and Grieg 66.
- Training.
  - Seeds 1-5, Adam with learning rate 0.001, batches of 32. The epoch with
    the lowest validation log loss is kept.
  - Mozart trains for 60 epochs. The other corpora train for
    round(60 × Mozart training size / their training size) epochs, so every
    run makes about the same number of updates: from 53 (Beethoven) to 242
    (Liszt).
  - Main penalty 0.01. The sensitivity check uses 0.001 and 0.1.
  - A gate of at least 0.1 counts as kept.
- Summary statistics. Gate means average the seeds within each fold, then
  the folds. "The largest gates are S" means the smallest mean gate in S is
  strictly above every other mean gate, so ties count against the hypothesis.

## Hypotheses (fixed before the first real run) and outcomes

| | Hypothesis (main penalty 0.01) | Outcome |
|---|---|---|
| H1a | Mozart next-chord: the two largest gates are 5 and 7 (the fifths) | Rejected. Largest: 3 (0.66), 2, 9; the fifths are 0.59 and 0.61 |
| H1b | Mozart recognition: the six largest gates are 2, 3, 4, 8, 9, 10 | Rejected. Largest: 5 (0.84), 3, 1, 6, 2 |
| H1c | In each task, Liszt and Grieg keep more third gates per run than Mozart and Bach | Rejected in both tasks. Every run in every corpus keeps all four thirds (4.00) |

Smoke test: `outputs/learned-graph-smoke` (1 epoch, main penalty).
Full run: `outputs/learned-graph/summary.json`, with each fold's seeds in
`outputs/learned-graph/<task>/<corpus>/penalty-<λ>/fold-<n>.json`. It took
about 4 h 20 min on 4 processes.

## Results

Accuracy is the mean ± sample standard deviation across the five folds (seed
means first).

### Chord recognition

| Corpus | Acc. λ=0.001 | Acc. λ=0.01 | Acc. λ=0.1 | Largest gates at λ=0.1 | Thirds kept, λ=0.1 |
|---|---|---|---|---|---|
| Bach | 69.2 | 69.4 ± 0.9 | 68.9 | 10, 3, 4, 11, 7 | 2.76 |
| Mozart | 79.3 | 79.4 ± 1.2 | 78.2 | 10, 4, 3, 9, 5 | 2.68 |
| Beethoven | 74.8 | 74.9 ± 2.5 | 74.4 | 10, 9, 4, 3, 6 | 3.12 |
| Chopin | 76.4 | 76.4 ± 3.0 | 76.7 | 10, 3, 9, 7, 6 | 2.60 |
| Liszt | 61.9 | 62.0 ± 6.4 | 63.3 | 10, 3, 9, 4, 8 | 3.88 |
| Grieg | 67.1 | 67.1 ± 4.5 | 67.9 | 10, 11, 3, 4, 9 | 3.36 |

Mean gates at λ=0.1, steps 1 to 11:

| Corpus | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Bach | 0.01 | 0.04 | 0.27 | 0.26 | 0.01 | 0.08 | 0.16 | 0.03 | 0.14 | 0.41 | 0.25 |
| Mozart | 0.05 | 0.06 | 0.20 | 0.25 | 0.17 | 0.11 | 0.08 | 0.03 | 0.20 | 0.36 | 0.06 |
| Beethoven | 0.04 | 0.05 | 0.18 | 0.18 | 0.03 | 0.12 | 0.10 | 0.07 | 0.24 | 0.36 | 0.10 |
| Chopin | 0.08 | 0.09 | 0.25 | 0.13 | 0.04 | 0.18 | 0.18 | 0.05 | 0.21 | 0.41 | 0.16 |
| Liszt | 0.22 | 0.26 | 0.39 | 0.29 | 0.08 | 0.23 | 0.21 | 0.27 | 0.36 | 0.51 | 0.20 |
| Grieg | 0.12 | 0.11 | 0.30 | 0.30 | 0.10 | 0.24 | 0.17 | 0.19 | 0.25 | 0.54 | 0.38 |

At λ=0.01 every recognition gate lies between 0.63 and 0.86. At λ=0.001 they
lie between 0.75 and 1.00.

### Next-chord prediction

| Corpus | Acc. λ=0.001 | Acc. λ=0.01 | Acc. λ=0.1 | Gate range λ=0.01 | Gate range λ=0.1 |
|---|---|---|---|---|---|
| Bach | 37.2 | 37.1 ± 2.8 | 37.0 | 0.53-0.62 | 0.03-0.14 |
| Mozart | 49.0 | 48.8 ± 1.6 | 48.6 | 0.57-0.66 | 0.05-0.16 |
| Beethoven | 45.2 | 44.8 ± 2.1 | 44.3 | 0.56-0.65 | 0.07-0.16 |
| Chopin | 40.0 | 40.0 ± 1.4 | 39.3 | 0.61-0.68 | 0.18-0.27 |
| Liszt | 28.6 | 28.7 ± 7.5 | 27.8 | 0.62-0.69 | 0.22-0.33 |
| Grieg | 27.1 | 26.8 ± 3.3 | 26.8 | 0.57-0.64 | 0.13-0.26 |

Figures (TikZ, for `\input`; drawn by `scripts/plot_gates.py`):
`outputs/learned-graph/gate-profile-0.01.tex` (main penalty) and
`outputs/learned-graph/gate-profile-0.1.tex` (sensitivity). The 0.1 figure is
the informative one.

## Post-hoc observations (not tested; formed after seeing the results)

- Recognition. At λ=0.1 the root reads its minor seventh (10 up) most
  strongly, in every corpus and every fold. Then it reads its thirds (3 and 4
  up) and the major sixth (9 up, the diminished seventh of `o7`). The fifth
  (7 up) stays low. This fits a simple reading: the fifth is shared by major
  and minor triads, so it tells the model little about the chord type, while
  the third and the seventh decide it. It also matches the earlier result
  that the best six-neighbour graphs include the step of 2.
- Next-chord prediction. Accuracy hardly changes when every gate falls to
  about 0.1, so the model needs little from its neighbours. Still, the Mozart accuracy of 48.8% is above every earlier
  equivariant graph (best 44.8%, Tonnetz 43.5%) and the transposed GRU
  (47.4%), with the same folds and the same checkpoint rule. A possible
  cause is the directional weights over all eleven directions, which the
  earlier models (a mean over neighbours) lacked. This is a comparison
  across separate experiments with a slightly different architecture, not a
  pre-registered test. A pre-registered follow-up could compare gates fixed
  at 1, learned gates and no connections with the same model.
- Corpora. At λ=0.1 Liszt and Grieg keep the most gates open in both tasks
  (third gates kept in next-chord prediction: Liszt 4.00, Grieg 3.88, Bach
  2.92, Mozart 2.24). They are also the corpora with the least data per fold and the most
  epochs. Weaker selection may reflect less data rather than more chromatic
  harmony, and these results cannot separate the two.

## Limitations

- The main penalty was too weak: the loss improvement each gate needs to stay
  open (0.01 nats per example) is smaller than what almost any direction
  provides. It was fixed in advance and is reported as it is.
- The gates are read at the checkpoint with the lowest validation loss. In
  next-chord prediction that is early: the median best epoch is 10 of 60 in
  Mozart and 6-9 in Liszt and Grieg. So the gates show the model before the
  penalty had much time to act. In recognition the median best epoch is 36
  of 60 in Mozart, but 11-15 in Grieg and Liszt.
- Checkpoints are selected on the held-out fold, as in the earlier
  experiments, so accuracies may be slightly optimistic.
- Fixed-norm weights make these models slightly different from the earlier
  ones.
- The fixed norm closes the escape only partly (found in code review after
  the run). It fixes the size of each whole matrix, so a step matrix can still
  move its weight onto the few hidden units the readout relies on, and a
  small gate can then do the work of a larger one. The possible gain is
  bounded by the square root of the layer width: 4 in recognition, about 2.8
  and 5.7 in the next-chord encoder and mixer. Gate sizes are therefore only
  roughly comparable, and the 0.1 threshold for "kept" is soft. Fixing the
  norm of each row instead would tighten this. That needs a new
  pre-registered run.
- Works follow the Romantic plan's rule (the name before the last hyphen), so
  each Chopin mazurka is its own work, and mazurkas of the same opus can sit
  in different folds. Treating an opus as one work would be stricter.
- Liszt has only 12 pieces in its folds, and its accuracy varies by 6-8
  points across folds.
- Gates are not identifiable across directions that carry the same
  information. A low gate means the model managed without that direction,
  not that the direction is useless.

## Literature check (focused, abstracts only, OpenAlex and arXiv)

No work found combines per-interval gates on a 12-pitch-class equivariant
graph, an L1 penalty, supervised harmony tasks and a comparison of composers.
That holds only within this search, which did not cover Google Scholar or
the full ISMIR proceedings. Closest:

- Emergent tonal geometry in learned embeddings:
  - Chuan, Agres and Herremans (2018), "From context to concept: exploring
    semantic relationships in music with word2vec", *Neural Computing and
    Applications*, doi:10.1007/s00521-018-3923-1.
  - Ebrahimzadeh, Bernardes and Stober (2026), "Emergent Tonal Structure in
    Learned Chord Embeddings and Its Relation to Tonal Tension",
    arXiv:2609.36460.
  - Storan, Tolias and Miolane (2026), arXiv:2610.00647: group symmetry alone
    can force such geometry. This is a caution against reading composer style
    into learned structure.
- A tonal space computed from data and compared across composers: Purwins,
  Graepel, Blankertz and Obermayer (2003), "Correspondence Analysis for
  Visualizing Interplay of Pitch Class, Key, and Composer".
- A learned pitch graph from audio: Lostanlen et al. (2020), "Learning the
  Helix Topology of Musical Pitch", ICASSP, doi:10.1109/icassp40776.2020.9053644.
- The gating technique: Liu et al. (2017), "Network Slimming", ICCV,
  doi:10.1109/iccv.2017.298 (L1 on scaling factors). Graph structure
  learning: Franceschi et al. (2019), LDS, arXiv:1903.11960; Kipf et al.
  (2018), NRI, arXiv:1802.04687.
- Scale invariance and weight decay: van Laarhoven (2017), arXiv:1706.05350.
- Transposition-equivariant harmony models already exist, so we must not
  claim to be the first: Luo (2024), Music102, arXiv:2410.18151.

None of these sources is in `report/references.bib` yet. The 2026 arXiv IDs
should be opened and checked before they are cited.

Unsafe claims: "first to learn a Tonnetz from data", "first equivariant
harmony model", and "the gates show what composers use".

## Reproduce

```sh
for spec in bach:bach_en_fr_suites,bach_solo beethoven:beethoven_piano_sonatas \
            chopin:chopin_mazurkas liszt:liszt_pelerinage grieg:grieg_lyric_pieces; do
    PYTHONPATH=src .venv/bin/python scripts/write_fold_plan.py --corpus data/raw/dcml-distant-listening \
        --subcorpora "${spec#*:}" --reserve configs/folds-romantic.toml --output "configs/folds-${spec%%:*}.toml"
done
PYTHONPATH=src .venv/bin/python scripts/learned_graph.py --output outputs/learned-graph --jobs 4
PYTHONPATH=src .venv/bin/python scripts/plot_gates.py --summary outputs/learned-graph/summary.json --penalty 0.1 --output outputs/learned-graph/gate-profile-0.1.tex
```

## Proposed README text (new subsection under "Experiments from notes")

### Learned step gates

`scripts/learned_graph.py` lets the transposition-equivariant models choose
their own graph. Every pitch class reads the pitch classes 1 to 11 semitones
up, each through its own weights and a gate between 0 and 1, and training
penalises the sum of the gates. It runs chord recognition and next-chord
prediction on Mozart and on five subcorpora of the Distant Listening Corpus,
with three penalty strengths. The script docstring records the hypotheses
fixed before the run. `scripts/write_fold_plan.py` wrote the whole-work fold
plans `configs/folds-{bach,beethoven,chopin,liszt,grieg}.toml`, and
`scripts/plot_gates.py` draws the gates as a TikZ figure. It takes about four
hours on four processes. On macOS or Linux:

```sh
python scripts/learned_graph.py --output outputs/learned-graph --jobs 4
python scripts/plot_gates.py --summary outputs/learned-graph/summary.json --penalty 0.1 --output outputs/learned-graph/gate-profile-0.1.tex
```

On Windows, using PowerShell:

```powershell
.\.venv\Scripts\python.exe scripts/learned_graph.py --output outputs/learned-graph --jobs 4
.\.venv\Scripts\python.exe scripts/plot_gates.py --summary outputs/learned-graph/summary.json --penalty 0.1 --output outputs/learned-graph/gate-profile-0.1.tex
```

The repository-structure tree also gains `scripts/learned_graph.py`,
`scripts/plot_gates.py`, `scripts/write_fold_plan.py`,
`src/tonnetz_gnn/models/gated.py`, `tests/test_gated.py` and the five fold
plans.

## Proposed report text (Spanish, for `experiments_results.tex`, after "Reconocimiento de acordes a partir de notas")

```latex
\section{Grafo aprendido}

Hasta aquí el grafo se fijaba de antemano. En este experimento es el modelo
equivariante el que elige qué intervalos usa. Cada clase de altura lee las
que están de 1 a 11 semitonos por encima, cada una con sus propios pesos y
multiplicada por una puerta entre 0 y 1, común a todas las capas. A la
pérdida se le suma la suma de las puertas multiplicada por una
penalización, así que una dirección que no aporta tiende a cerrarse. Las
matrices de pesos tienen tamaño fijo. Sin esa restricción, el modelo podría
encoger una puerta y agrandar sus pesos en la misma proporción: calcularía
lo mismo y la penalización no mediría nada.

Se usan las dos tareas anteriores, reconocer el acorde a partir de las
notas y predecir el siguiente acorde, en Mozart y en cinco subcorpus del
Distant Listening Corpus: Bach (suites inglesas y francesas y obras para
instrumento solo), las sonatas de Beethoven, las mazurcas de Chopin, los
\emph{Años de peregrinaje} de Liszt y las \emph{Piezas líricas} de Grieg.
Cada corpus tiene sus propios grupos de obras completas y una parte de
prueba que no se evalúa. Antes de la ejecución se fijó una penalización
principal de 0{,}01, con 0{,}001 y 0{,}1 como control, y tres hipótesis.
En la predicción de Mozart dominarían las quintas. En el reconocimiento de
Mozart dominarían las terceras y el paso de dos semitonos. Liszt y Grieg
conservarían más terceras que Mozart y Bach.

Las tres hipótesis se rechazan. Con la penalización principal las puertas
apenas se separan: en todas las ejecuciones siguen abiertas las once, entre
0{,}53 y 0{,}86, y todas conservan las cuatro terceras, de modo que ningún
corpus conserva más que otro. La penalización era demasiado débil para
obligar al modelo a elegir. Con la de 0{,}1, en cambio, el reconocimiento
muestra un perfil claro y común a los seis corpus
(figura~\ref{fig:gate_profile}). La puerta más abierta es la de la séptima
menor sobre la fundamental, en los cinco grupos de cada corpus. Le siguen
las terceras y la sexta mayor, y la quinta queda baja. Esta lectura es
posterior al resultado, pero tiene sentido musical: la quinta justa es
común a los acordes mayores y menores, mientras que la tercera y la séptima
deciden de qué acorde se trata. En la predicción del siguiente acorde
ninguna penalización produce un perfil. Las puertas bajan todas a la vez y
el acierto casi no cambia: en Mozart es del 48{,}8\,\% con 0{,}01 y del
48{,}6\,\% con todas las puertas en torno a 0{,}1.

\begin{figure}[htbp]
  \centering
  \input{figures/gate-profile.tex}
  \caption{Puertas aprendidas con la penalización de 0{,}1: media de las
  semillas y después de los grupos. Cada columna indica a cuántos semitonos
  por encima está la clase de altura que se lee; cuanto más oscura la
  celda, más abierta la puerta.}
  \label{fig:gate_profile}
\end{figure}

Ese 48{,}8\,\% supera a todos los grafos de la
tabla~\ref{tab:graph_comparison} y a la GRU directa (47{,}44\,\%), con los
mismos grupos y la misma regla de selección. Puede deberse a que aquí cada
dirección tiene sus propios pesos en vez de promediar a las vecinas, pero
la comparación no se fijó de antemano y la arquitectura no es idéntica.
Quedan dos limitaciones más. Las puertas se leen en la época de menor
pérdida de validación, y en la predicción esa época llega pronto (la
mediana es la 10 de 60 en Mozart), antes de que la penalización haya
actuado del todo. Además, Liszt y Grieg, los corpus que conservan más
puertas con la penalización fuerte, son también los que tienen menos
datos, y con estos resultados no se puede separar el estilo de la falta de
datos.
```

To use the figure, copy `outputs/learned-graph/gate-profile-0.1.tex` to
`report/figures/gate-profile.tex`. The bibliography entries above would need
adding if the related-work section cites them.
