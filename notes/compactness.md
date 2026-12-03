# Are explanations compact on the Tonnetz?

Branch `idea-compactness`. Question: do the three pitch classes that an
explanation ranks highest lie close together on the Tonnetz, as a triangle (a
major or minor triad) or as touching triangles?

## Short answer

It depends on the model, and the Tonnetz does not win across the board.

- In chord recognition from notes, the explanations of every model except
  the one without connections are more Tonnetz-compact than random sounding
  notes (H2a). All of them except the fifths-only model are also more compact
  on the Tonnetz than on the circle of fifths or the chromatic scale (H2b).
  Most of this is expected, because the explanations point at the chord's
  tones and a triad is a Tonnetz triangle. Only the Tonnetz recogniser beats
  the plain reference of "the three longest-sounding notes", in 5 of 5 folds.
- In next-chord prediction, the three GRUs meet H2a with a small effect
  (mid-rank 0.44-0.47, where 0.5 is chance). H2b is rejected for all of them
  in every fold. Their top notes are more compact on the circle of fifths and
  form a triad less often than random notes do, which fits the earlier edge
  ablation: the models rely on fifths.
- In the equivariant next-chord models, the graph a model communicates along
  shapes the geometry of its explanations. Of the 13 graphs, H2b holds for
  the Tonnetz model, narrowly over the fifths, and barely for steps 1-3-5.
  The Tonnetz model's top notes form a triad more often than any other
  model's (31% against 14% for random notes). Steps 2-3-5 and 2-4-5 give
  explanations that are more Tonnetz-compact by the primary measure.

These are post-hoc explanations (integrated gradients). The measures describe
the explanations. They do not show how a model computes.

## Literature check

Searched on 2026-12-03 (arXiv, HAL, OpenAlex, Crossref; Semantic Scholar was
rate-limited, Google Scholar not checked). I found no published measure of
how compact model explanations are on the Tonnetz or the circle of fifths. The
nearest work is:

- Bigo, Andreatta, Giavitto, Michel and Spicher (2013), *Computation and
  Visualization of Musical Structures in Chord-Based Simplicial Complexes*,
  MCM 2013, pp. 38-51, https://hal.science/hal-00925748v1. Their measure,
  called "compliance", is the share of a pitch-class set's possible simplices
  that exist in a chord complex, averaged over a piece and weighted by
  duration. The most compact complex depends on the repertoire: for example,
  C(3,4,5), the Tonnetz, for the second movement of Beethoven's Ninth, and
  C(2,3,7) for Schoenberg Op. 19 No. 6.
- Bigo and Andreatta (2016), *Topological Structures in Computer-Aided Music
  Analysis*, in Meredith (ed.), *Computational Music Analysis*, Springer,
  pp. 57-80, https://hal.science/hal-01263349v1. Same idea, compared with a
  chance level for each complex: a Bach chorale is compact in K[3,4,5], and
  Debussy's *Voiles* in the whole-tone complex.
- Karystinaios, Foscarin and Widmer (2024), *SMUG-Explain*,
  https://arxiv.org/abs/2405.09241 (only the abstract was read). It
  attributes predictions of score graph networks to notes, with no Tonnetz or
  circle-of-fifths measure.

So the measure here applies Bigo's question (is a set of notes compact in a
given space, compared with chance?) to explanations instead of to scores. It
has two differences from his: it uses graded path distances instead of
simplex counts, since for three notes his 2-compactness is just 0 or 1, and
an exact null for each example instead of a whole-complex chance level. As
far as this focused search goes, the combination is new. A citation search
on Bigo et al. (2013) is the most likely place a counterexample would turn up.

## Method

Script: `scripts/compactness.py`. Measure: `src/tonnetz_gnn/evaluation/compactness.py`.
Test: `tests/test_compactness.py`. The script docstring records the
hypotheses and settings, written before the first real run.

1. Explanations. Integrated gradients of the predicted chord's log
   probability, 256 steps, validation examples only.
   - Next chord: the project's attributions per tone and root flag of each
     earlier chord. A pitch class's score is its attribution summed over the
     (up to eight) earlier chords.
   - Recognition: a baseline with no notes sounding. A pitch class's score is
     the sum over its two inputs (how long it sounds, and whether it is the
     bass).
2. Top three. The three sounding pitch classes with the highest signed
   score, meaning the notes that most favour the prediction.
3. Graphs. Tonnetz (steps 3, 4, 5), circle of fifths (5) and chromatic
   scale (1). For each graph: whether the three notes form a connected
   subgraph, and their mean pairwise shortest-path distance. On the Tonnetz,
   also whether they form a major or minor triad (an augmented triad also has
   all three pairs joined, but it is not a triangle of the Tonnetz).
4. Null. Three pitch classes chosen at random from the example's sounding
   ones. The request asked for random draws with a fixed seed. I computed the
   exact average over every possible choice instead: it is the value that
   infinitely many draws would give, with no sampling noise. The fixed seed
   (0) is used only to break ties in the reference below.
5. Primary measure: mid-rank. Among all choices of three sounding notes,
   the share that are strictly closer than the top three, plus half of those
   at the same distance. Random choice gives 0.5 on average; lower is more
   compact. Raw distances are not comparable between graphs: the Tonnetz is
   at most 2 steps across, the two circles 6. A rank is comparable.
6. Reference, not a hypothesis. The three notes that sound in most earlier
   chords (next chord) or sound longest (recognition). This shows how compact
   frequent notes are without any explanation.
7. Examples with three or fewer sounding pitch classes have no choice to make
   and are left out: 0.4% of next-chord examples and 52% of recognition
   chords, whose notes cover three or fewer pitch classes.
8. Units. Each checkpoint gives means over its examples. Seeds are averaged
   within each fold, and the five folds of `configs/folds-all-movements.toml`
   are the unit of comparison, as in the rest of the project.

Hypotheses, per model:
- H2a: Tonnetz mid-rank below 0.5 in at least 4 of 5 folds.
- H2b: Tonnetz mid-rank below the fifths mid-rank and below the chromatic
  mid-rank, each in at least 4 of 5 folds.

Model comparisons are exploratory: per-fold differences, with no predicted
direction.

Runs:
- Next chord: every fold and seed of `chord-transposed`, `tonnetz-gru` and
  `node-gru` in `outputs-main/cross-validation-all-movements` (75
  checkpoints), and of the 13 equivariant graphs in
  `outputs-main/graphs-all-movements` (325 checkpoints).
- Recognition: seed 1 of each model of `recognition.py --directional` (two
  layers), 35 networks. `recognition.py` gained `--checkpoints` (save each
  network, never overwriting) and `--seeds`. The retrained seed-1 networks
  reproduce the earlier `outputs-main/recognition-directional` seed-1
  accuracies exactly, in every fold and model.

K284 and the Romantic test group were not used. The recognition retrain
repeats its usual Mozart-to-Romantic shift test on the Romantic *folds*, as
before.

## Results

Mid-rank, mean over 5 folds (0.5 = random sounding notes, lower = more
compact). "Triad" is the share of examples whose top three form a major or
minor triad. The null is in brackets.

### Chord recognition (seed 1)

| Model | Tonnetz | Fifths | Chromatic | Triad | H2a | H2b |
|---|---|---|---|---|---|---|
| pitch-class profile | 0.387 | 0.508 | 0.655 | 0.44 (0.18) | 5/5 yes | yes |
| tonal centroid* | 0.407 | 0.470 | 0.563 | 0.34 (0.18) | (5/5) | (yes) |
| tonnetz | **0.329** | 0.428 | 0.588 | 0.44 (0.18) | 5/5 yes | yes |
| fifths | 0.472 | **0.291** | 0.504 | 0.09 (0.18) | 5/5 yes | no (0/5 vs fifths) |
| steps-2-4-5 | 0.401 | 0.544 | 0.662 | 0.40 (0.18) | 5/5 yes | yes |
| none | 0.532 | 0.513 | 0.478 | 0.14 (0.18) | 0/5 no | no |
| complete | 0.401 | 0.547 | 0.667 | 0.43 (0.18) | 5/5 yes | yes |
| *reference: longest three notes* | 0.385 | 0.483 | 0.580 | 0.39 (0.18) | | |

\* The tonal-centroid explanations fail completeness: the attributions miss
the change in log probability by about 3.1 on average, against 0.005 or less
for every other recogniser. The centroid divides by the total activity, so
scaling all notes together, which is the path integrated gradients takes,
leaves it unchanged. Its scores are not a valid explanation and are excluded
from the conclusions. Changing the baseline now would be a post-hoc fix, so I
left it.

- The Tonnetz recogniser is the most Tonnetz-compact, ahead of fifths,
  none, steps 2-4-5 and the profile model in 5 of 5 folds. It is also the
  only model below the "longest notes" reference in all 5 folds. The others
  are at or above that reference: they point at chord tones, which are
  Tonnetz-compact anyway.
- The fifths recogniser's explanations are compact on the circle of fifths
  (0.29), not on the Tonnetz.

### Next chord, GRUs (5 folds x 5 seeds)

| Model | Tonnetz | Fifths | Chromatic | Triad | Fifths connected | H2a | H2b |
|---|---|---|---|---|---|---|---|
| chord-transposed | 0.443 | **0.295** | 0.627 | 0.09 (0.14) | 0.45 (0.10) | 5/5 yes | no (0/5) |
| tonnetz-gru | 0.462 | 0.342 | 0.606 | 0.09 (0.14) | 0.37 (0.10) | 5/5 yes | no (0/5) |
| node-gru | 0.471 | 0.367 | 0.613 | 0.09 (0.14) | 0.37 (0.10) | 5/5 yes | no (0/5) |
| *reference: most frequent three* | 0.273 | 0.282 | 0.667 | 0.43 (0.14) | 0.28 (0.10) | | |

- The top notes of next-chord explanations tend to be a chain of fifths
  (three neighbours on the circle of fifths in 37-45% of examples, against
  10% by chance). They form a triad less often than random notes. So the
  most important notes for the next chord are, for example, the roots and
  fifths of the surrounding chords rather than one triad.
- The plain frequent-notes reference is much more Tonnetz-compact (0.27) than
  any explanation. The explanations pick notes that are less frequent than
  the most common ones and more spread out on the Tonnetz.
- Tonnetz GRU minus independent-node GRU: -0.009 on the Tonnetz mid-rank
  (lower in 4 of 5 folds), which is negligible.

### Next chord, equivariant models (5 folds x 5 seeds)

| Graph | Tonnetz | Fifths | Chromatic | Triad | H2a | H2b |
|---|---|---|---|---|---|---|
| tonnetz (3-4-5) | 0.383 | 0.409 | 0.560 | **0.31** | 5/5 yes | yes (5/5, 5/5) |
| steps-2-3-5 | **0.310** | 0.186 | 0.673 | 0.28 | 5/5 yes | no |
| steps-2-4-5 | 0.346 | 0.277 | 0.637 | 0.25 | 5/5 yes | no |
| steps-1-2-5 | 0.390 | 0.246 | 0.649 | 0.14 | 5/5 yes | no |
| steps-1-2-4 | 0.413 | 0.367 | 0.564 | 0.23 | 5/5 yes | no |
| steps-1-3-4 | 0.426 | 0.239 | 0.609 | 0.07 | 5/5 yes | no |
| steps-1-3-5 | 0.460 | 0.479 | 0.566 | 0.18 | 5/5 yes | yes (4/5, 5/5) |
| steps-1-4-5 | 0.493 | 0.431 | 0.481 | 0.16 | 3/5 no | no |
| steps-2-3-4 | 0.556 | 0.556 | 0.510 | 0.12 | 0/5 no | no |
| steps-1-2-3 | 0.574 | 0.469 | **0.346** | 0.12 | 0/5 no | no |
| fifths | 0.395 | **0.102** | 0.707 | 0.03 | 5/5 yes | no |
| none | 0.563 | 0.560 | 0.432 | 0.12 | 0/5 no | no |
| complete | 0.515 | 0.505 | 0.454 | 0.17 | 1/5 no | no |

Null triad share 0.14; the frequent-notes reference is the same as for the GRUs.

- The graph a model communicates along shapes where its explanations lie:
  - the fifths model is very compact on the circle of fifths (0.10);
  - steps 1-2-3 is compact on the chromatic scale (0.35);
  - no connections, or all of them, gives explanations near chance or worse.
- H2b holds for the Tonnetz model, in 5 of 5 folds against both other graphs.
  The margin over the fifths is small (0.383 against 0.409). The steps 1-3-5
  model also passes, narrowly.
- On the Tonnetz mid-rank the Tonnetz model ranks 3rd of the 10 graphs with
  six neighbours, behind steps 2-3-5 and 2-4-5, whose explanations are even
  more compact on the fifths. Its top notes form a triad more often than
  those of any of the 13 models.
- Tonnetz model minus fifths model, on the Tonnetz mid-rank: -0.012 (lower in
  3 of 5 folds). The two are about equally Tonnetz-compact, but the fifths
  model is far more fifths-compact.

### Verdicts

| Hypothesis | Recognition (6 valid models) | GRUs (3) | Equivariant (13) |
|---|---|---|---|
| H2a | supported for 5, rejected for `none` | supported for 3 (weak) | supported for 8, rejected for 5 |
| H2b | supported for 4, rejected for fifths and none | rejected for 3 | supported for tonnetz and steps-1-3-5, rejected for 11 |

## Limitations

- Ties limit the Tonnetz. Tonnetz distances take few values (1 or 2), so
  many choices tie and its mid-rank cannot fall as low as on the circles.
  This works against the Tonnetz in H2b. The GRU result does not depend on it,
  though: their top notes are connected on the circle of fifths 3.7 times as
  often as chance, and they form a triad less often than chance.
- Recognition is partly circular. Chord tones are triads, so explanations
  that find the chord tones are Tonnetz-compact by construction. The
  longest-notes reference is the fairer comparison.
- Coverage. Recognition used one seed and only the chords with at least
  four sounding pitch classes (48% of them).
- Choices. The top three use signed scores, meaning notes that favour the
  prediction. Notes that count strongly against it are not "important" here.
  Summing over earlier chords ignores which chord a note came from.
- Post-hoc explanations. The tonal-centroid recogniser shows that
  integrated gradients can fail for some input transforms. Completeness is
  recorded for every checkpoint: at most 0.035 for every next-chord model,
  and 0.005 or less for every recogniser except the centroid.

## Files and commands

Results (all new, under `outputs/` in this worktree):
`outputs/compactness/recognition.json`, `next-chord-gru.json` and
`next-chord-equivariant.json`, with logs. Seed-1 recognition networks are in
`outputs/recognition-directional-seed-1/`. Smoke runs are in `outputs/smoke/`.
Each JSON holds the settings and hypotheses text, per-checkpoint means
(including the completeness error and the share of examples kept), per-fold
values with mean and standard deviation, the H2a/H2b fold counts, and the
paired comparisons.

```sh
export PYTHONPATH=src
.venv/bin/python scripts/recognition.py --directional --seeds 1 --checkpoints --jobs 4 --output outputs/recognition-directional-seed-1
.venv/bin/python scripts/compactness.py --task recognition --runs outputs/recognition-directional-seed-1 --models "pitch-class profile,tonal centroid,tonnetz,fifths,steps-2-4-5,none,complete" --pairs "tonnetz:fifths,tonnetz:none,tonnetz:steps-2-4-5,tonnetz:pitch-class profile" --output outputs/compactness/recognition.json
.venv/bin/python scripts/compactness.py --task next-chord --runs outputs-main/cross-validation-all-movements --models chord-transposed,tonnetz-gru,node-gru --pairs tonnetz-gru:node-gru,tonnetz-gru:chord-transposed --output outputs/compactness/next-chord-gru.json
.venv/bin/python scripts/compactness.py --task next-chord --runs outputs-main/graphs-all-movements --models tonnetz,steps-1-2-3,steps-1-2-4,steps-1-2-5,steps-1-3-4,steps-1-3-5,steps-1-4-5,steps-2-3-4,steps-2-3-5,steps-2-4-5,fifths,none,complete --pairs tonnetz:fifths,tonnetz:none,tonnetz:complete --output outputs/compactness/next-chord-equivariant.json
```

With four processes on the shared machine, the equivariant run took about
two hours; the others took minutes.

## Proposed README text

For the list under "More explanation checks":

```markdown
- `scripts/compactness.py` takes the three pitch classes each explanation
  scores highest and measures how close together they lie on the Tonnetz,
  the circle of fifths and the chromatic scale, against every choice of three
  sounding pitch classes. `--task recognition` reads networks saved by
  `recognition.py --checkpoints`; `--seeds` limits which seeds are trained.
```

Example commands: those in "Files and commands" above, with the usual
Windows variants. Add `scripts/compactness.py`,
`src/tonnetz_gnn/evaluation/compactness.py` and `tests/test_compactness.py`
to the repository tree.

## Proposed report text (Spanish)

For `experiments_results.tex`, after the explanation checks. New references
for `references.bib` are listed after the text.

```latex
\subsection{Compacidad de las explicaciones en el Tonnetz}

Si un modelo razona como un analista, cabría esperar que las notas que su
explicación señala como más importantes estén juntas en el Tonnetz: que
formen un triángulo, es decir, una tríada mayor o menor, o triángulos
vecinos. Bigo y sus coautores midieron algo parecido en las obras
musicales, con la proporción de símplices de un conjunto de notas que
existen en un complejo de acordes \citep{bigo2013,bigo2016}. No hemos
encontrado trabajos que apliquen esta idea a las explicaciones de un
modelo.

Para cada ejemplo de validación se toman las tres clases de altura con
mayor atribución, según gradientes integrados (son explicaciones
\emph{post hoc}). Se mide si forman un subgrafo conexo y su distancia
media en tres grafos: el Tonnetz, el círculo de quintas y la escala
cromática. La referencia son todas las elecciones posibles de tres clases
de altura entre las que suenan en el ejemplo. La medida principal es el
rango medio: la proporción de esas elecciones que quedan estrictamente más
cerca, más la mitad de los empates. Al azar vale 0,5, y cuanto más bajo,
más compacta es la explicación. A diferencia de la distancia, el rango se
puede comparar entre grafos de distinto tamaño. Antes de calcularlo se
fijaron dos hipótesis para cada modelo, con al menos cuatro de los cinco
grupos de validación como criterio: H2a, las tres notas son más compactas
en el Tonnetz que tres notas al azar; H2b, son más compactas en el Tonnetz
que en el círculo de quintas y que en la escala cromática.

En el reconocimiento de acordes, todos los modelos con conexiones entre
notas cumplen H2a. Todos menos el de solo quintas cumplen también H2b. El
resultado es en buena parte esperable, porque las explicaciones señalan
las notas del acorde y una tríada es un triángulo del Tonnetz. Solo el
modelo sobre el Tonnetz es más compacto (0,33) que las tres notas que más
suenan (0,39), y lo es en los cinco grupos. El modelo de quintas, en
cambio, da explicaciones compactas en el círculo de quintas (0,29). Las
explicaciones del modelo sobre el centroide tonal no cumplen la
completitud: el centroide no cambia si todas las notas se escalan a la
vez, que es justo el camino que recorren los gradientes integrados. Por
eso se excluyen.

En la predicción del siguiente acorde, las GRU cumplen H2a por poco (entre
0,44 y 0,47) y no cumplen H2b en ningún grupo: sus notas principales son
más compactas en el círculo de quintas (entre 0,30 y 0,37). Entre un 37
y un 45~\% de las veces son tres notas seguidas en el círculo de quintas,
como do, sol y re, frente al 10~\% del azar, y forman una tríada menos a
menudo que tres notas al azar. Esto concuerda con la ablación de aristas,
según la cual los modelos dependen de las quintas. La GRU con Tonnetz y la GRU de nodos independientes apenas se distinguen. En los
modelos equivariantes, el grafo condiciona la geometría de la explicación:
el modelo de quintas es muy compacto en el círculo de quintas (0,10) y el
de pasos 1, 2 y 3 lo es en la escala cromática. De los trece, solo cumplen
H2b el modelo sobre el Tonnetz, en los cinco grupos, y por poco el de pasos
1, 3 y 5. La ventaja del Tonnetz sobre las quintas es pequeña (0,38 frente
a 0,41), pero sus tres notas forman una tríada con más frecuencia que las
de cualquier otro modelo (31~\% frente al 14~\% del azar).

Las explicaciones resultan compactas en el grafo por el que el modelo
comunica las notas, que no tiene por qué ser el Tonnetz. En las GRU, cuyo
estado oculto mezcla todas las notas, aparece la geometría de las quintas,
incluso en la que pasa mensajes por el Tonnetz antes de la GRU.
```

```bibtex
@inproceedings{bigo2013,
  author = {Bigo, L. and Andreatta, M. and Giavitto, J.-L. and Michel, O. and Spicher, A.},
  title = {Computation and Visualization of Musical Structures in Chord-Based Simplicial Complexes},
  booktitle = {Mathematics and Computation in Music (MCM 2013)},
  publisher = {Springer},
  pages = {38--51},
  year = {2013},
  url = {https://hal.science/hal-00925748v1}
}

@incollection{bigo2016,
  author = {Bigo, L. and Andreatta, M.},
  title = {Topological Structures in Computer-Aided Music Analysis},
  booktitle = {Computational Music Analysis},
  editor = {Meredith, D.},
  publisher = {Springer},
  pages = {57--80},
  year = {2016},
  url = {https://hal.science/hal-01263349v1}
}
```
