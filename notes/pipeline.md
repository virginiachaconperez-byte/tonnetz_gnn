# Notes-to-chord pipeline (idea 3)

Branch `idea-pipeline`. Nothing here has been committed. README.md and the report are
unchanged; the proposed text for both is at the end of this file.

## 1. Faster chord-change detection

`scripts/harmonic_change.py` used to rescan every note state of a piece for every window,
so a piece with n states cost about n² steps. Now it finds, by binary search, the few
states that can overlap the window and reads only those. The full run took about 40
minutes (the README's figure; I did not time the old version again). It now takes 66
seconds.

The first try used cumulative sums per pitch class, as planned. Those sums are exact
fractions, while the old code added floating-point numbers one state at a time. The
rounding differed, so some near-equal scores swapped order and average precision moved
in the fifth decimal (0.341327 against 0.341342, for example). That run is kept in
`outputs/harmonic-change-fast/`. The binary-search version adds the same numbers in the
same order as before. Its output, `outputs/harmonic-change/average-precision.json`, is
byte-identical to `outputs-main/harmonic-change/average-precision.json`.

`_candidates` now also returns each candidate's onset, which the pipeline needs.

## 2. Method

Script: `scripts/pipeline.py`. Its docstring fixed the design and hypotheses before the
first run. A 1-epoch smoke test (`outputs/pipeline-smoke/`) ran before the real run
(`outputs/pipeline/summary.json`, log in `outputs/pipeline.log`). The design was not
changed after either run.

- Segmenters. Every point where the sounding notes change is a candidate boundary.
  - *Tonal centroid / pitch class:* the change score from `harmonic_change.py`, with
    one-quarter-note windows. A candidate becomes a boundary if its score reaches a
    threshold and no candidate within a minimum distance scores higher (peak picking).
    For each held-out fold, the threshold (training-score quantiles 0.00 to 0.95) and the
    distance (0, ¼, ½, 1 or 2 quarter notes) are chosen on the four training folds by the
    segmentation score.
  - *Oracle:* the annotated chord changes.
  - *Beat:* one segment per beat, counted from each bar line. Compound metres such as
    6/8 get dotted beats.
- Recognisers, trained on annotated chords with the features of
  `scripts/recognition.py`: the direction-aware Tonnetz model (steps 3-4-5, two layers)
  and the pitch-class-profile MLP. 60 epochs, seeds 1-5. To keep the held-out fold unseen,
  each model trains on three folds and picks its epoch on the fourth. This differs from
  `recognition.py`, which picks the epoch on the fold it evaluates. A segment is described
  by the notes sounding in it, like an annotated chord. A segment without notes gets no
  label, which counts as wrong.
- Metrics (definitions as in mir_eval's `chord.py`, Raffel et al. 2014):
  - *Accuracy* is time-weighted chord symbol recall: the share of annotated time with the
    right root and type. Only chords whose type is in the plan's 13 types count.
  - *Over-segmentation* is 1 minus the directional Hamming distance of the reference
    within the estimate. *Under-segmentation* is the same with the roles swapped. The
    *segmentation score* is the minimum of the two. Adjacent annotated chords with the
    same root and type form one reference segment.
  - Time is pooled over the pieces of a fold.
- Data. Mozart uses the five folds of `configs/folds-all-movements.toml`, each held out
  once; K284 is never read. Shift test: groups 1-5 of `configs/folds-romantic.toml`, scored
  with each Mozart fold's models and thresholds; group 6 is never read.
- Hypotheses:
  - *H3a:* with each recogniser, tonal-centroid segmentation beats pitch-class
    segmentation on Mozart. The mean paired difference must be above zero and positive in
    at least 4 of 5 folds.
  - *H3b:* with tonal-centroid segmentation on Mozart, the Tonnetz recogniser is no more
    than 0.5 points below the MLP (non-inferiority).
  - The Romantic results are checked with the same criteria as a secondary test.

## 3. Results

Accuracy in %, mean over the five folds (± sample standard deviation across folds):

| Segmentation | Mozart, Tonnetz | Mozart, MLP | Romantic, Tonnetz | Romantic, MLP |
|---|---|---|---|---|
| Tonal centroid | 56.5 ± 1.8 | 56.4 ± 1.9 | 51.5 ± 1.3 | 51.8 ± 1.3 |
| Pitch class | 56.2 ± 2.7 | 56.0 ± 2.9 | 50.2 ± 0.4 | 50.6 ± 0.3 |
| Beat | 63.2 ± 3.4 | 62.8 ± 3.4 | 56.9 ± 0.4 | 57.3 ± 0.3 |
| Oracle | 82.9 ± 2.4 | 83.0 ± 2.6 | 75.1 ± 0.5 | 75.8 ± 0.5 |

Segmentation quality (fold means; the segmentation does not depend on the recogniser):

| Segmentation | Mozart over | Mozart under | Mozart segments per reference | Romantic over | Romantic under | Romantic segments per reference |
|---|---|---|---|---|---|---|
| Tonal centroid | 0.800 | 0.791 | 0.91 | 0.815 | 0.778 | 0.87 |
| Pitch class | 0.781 | 0.789 | 0.94 | 0.809 | 0.759 | 0.86 |
| Beat | 0.573 | 0.942 | 1.60 | 0.493 | 0.956 | 1.82 |

The tuned settings were the same in every fold: a minimum distance of ½ quarter note and
a threshold at the 65th or 70th percentile of the training scores.

**H3a: rejected on Mozart, supported on the Romantic shift test.**

| Recogniser | Mozart: tonal centroid minus pitch class | Folds positive | Romantic | Folds positive |
|---|---|---|---|---|
| Tonnetz | +0.25 points | 2/5 | +1.31 | 5/5 |
| MLP | +0.39 points | 3/5 | +1.20 | 5/5 |

On Mozart one fold (+2.4) carries the mean, and two folds go the other way. On the
Romantic pieces the centroid is better with every Mozart-trained model. The tonal
centroid also gives better segmentation scores in both corpora, except for a tie on
Mozart under-segmentation.

**H3b: holds.** With tonal-centroid segmentation, Tonnetz minus MLP is +0.10 points on
Mozart (folds: −0.49, −0.04, +0.52, 0.00, +0.49), within the 0.5-point margin. On the
Romantic test it is −0.35 points, still within the margin but negative in all five folds.
Across all segmentations, the Romantic gap is −0.35 to −0.64 points: the Tonnetz model
transfers slightly worse than the MLP. "At least as good" here means "not more than half
a point worse". The Tonnetz recogniser does not beat the MLP.

**Not hypothesised: one segment per beat beats both change-score segmenters**, by about
seven points on Mozart and five on the Romantic pieces. The explanation is post hoc.
Peak picking was tuned for a balanced segmentation score, and it ends with fewer segments
than reference chords (0.91 per reference segment). Each missed change merges two chords
into one segment, and that segment can get only one of the two labels right. Beat
segments split chords into too many pieces (1.6 per reference), but a recogniser can
still name each piece correctly, so over-segmentation costs little accuracy. The best
balance between over- and under-segmentation is therefore not the best setting for
accuracy. Tuning the threshold for accuracy, or segmenting jointly with recognition, would
be the next test, but it was not pre-registered and was not run.

The oracle accuracy (82.9%) is above the 79.3% chord accuracy of `recognition.py`. The
measures differ: time-weighted here, per chord there, with merged same-label chords and a
different epoch selection. They should not be compared directly.

## 4. Limitations

- The window length (one quarter note) was taken from the earlier `harmonic_change.py`
  result, which used every Mozart fold, including each fold that is held out here. The
  threshold and distance were tuned on training folds only.
- The segment span comes from the first and last annotated chord, as in the evaluation of
  the reference.
- The recognisers learn from annotated chords, not from predicted segments, so they never
  see the mixed segments that segmentation errors create.
- Time is pooled over the pieces of a fold; mir_eval averages per piece.
- Romantic chord types outside the Mozart vocabulary (mM7) are left out of the accuracy.
- Five folds give only five paired differences per comparison.

## 5. Literature check

Sources checked by a search agent: metadata, abstracts and code; the full texts behind
the ACM and AES paywalls were not read.

- Harte, Sandler and Gasser (2006), "Detecting harmonic change in musical audio",
  Proc. 1st ACM Workshop on Audio and Music Computing Multimedia, 21-26,
  doi:10.1145/1178723.1178727. Defines the tonal centroid and a harmonic change detection
  function whose peaks mark chord changes, on audio.
- Raffel et al. (2014), "mir_eval: A Transparent Implementation of Common MIR Metrics",
  Proc. ISMIR, 367-372, doi:10.5281/zenodo.1416527. The `directional_hamming_distance`,
  `overseg`, `underseg` and `seg` (the minimum of the two) used here follow its `chord.py`,
  which cites Harte's 2010 PhD thesis.
- Degani et al. (2015), "Harmonic Change Detection for musical chords segmentation", IEEE
  ICME, doi:10.1109/icme.2015.7177404. Variants of the same function, on audio.
- Symbolic segmentation and labelling already exist:
  - Pardo and Birmingham (2002), Computer Music Journal 26(2), doi:10.1162/014892602760137167.
  - Masada and Bunescu (2019), semi-Markov CRF, TISMIR 2(1), doi:10.5334/tismir.18.
  - Chen and Su (2019), Harmony Transformer, ISMIR, doi:10.5281/zenodo.3527793.
  - Graph networks over score notes: Karystinaios and Widmer (2023), arXiv:2307.03544.
- We found no prior work that computes the tonal-centroid change function from score
  notes or uses a graph network over the twelve-pitch-class Tonnetz as a chord classifier.
  The search was limited (no Google Scholar, no full ISMIR proceedings), so this should be
  written as "we found no prior…", never as "the first".

To add to `report/references.bib` if the text below is used: `harte2006`, `raffel2014`.

## 6. How to run

```sh
PYTHONPATH=src .venv/bin/python scripts/harmonic_change.py --output outputs/harmonic-change/average-precision.json
PYTHONPATH=src .venv/bin/python scripts/pipeline.py --output outputs/pipeline
PYTHONPATH=src .venv/bin/python -m unittest tests.test_pipeline
```

The pipeline takes about 8 minutes with the default 4 processes.

## 7. Proposed README text

Replace "It takes about 40 minutes." in "Chord-change detection" with "It takes about a
minute.", and add after that section:

> ### Chord analysis from notes
>
> `scripts/pipeline.py` analyses a score in two steps. It first cuts the score into
> segments, by peak picking on the change scores of `harmonic_change.py` (tonal centroid
> or pitch classes), at the annotated chord changes, or at every beat. It then names each
> segment with the direction-aware Tonnetz model or the pitch-class-profile network from
> `recognition.py`. Peak-picking settings are tuned on the training folds. The script
> reports time-weighted chord accuracy and over- and under-segmentation (directional
> Hamming distance), on Mozart and on the Romantic corpus. Its docstring records the
> hypotheses fixed before the run. On macOS or Linux:
>
> ```sh
> python scripts/pipeline.py --output outputs/pipeline
> ```
>
> On Windows, using PowerShell:
>
> ```powershell
> .\.venv\Scripts\python.exe scripts/pipeline.py --output outputs/pipeline
> ```

Also add `pipeline.py` to the scripts list under "Repository structure".

## 8. Proposed report section (Spanish)

To go after «Detección de cambios de acorde» in `report/sections/experiments_results.tex`.

```latex
\section{Análisis armónico completo a partir de notas}

Los dos experimentos anteriores parten de información que un analista no
tiene: el reconocimiento conoce los límites de cada acorde y la detección
de cambios no pone nombre a los acordes. Aquí se encadenan. Primero se
divide la partitura en segmentos y después se reconoce el acorde de cada
uno con el modelo de grafo direccional sobre el Tonnetz o con la red sobre
el perfil de clases de altura. Los segmentos salen de los picos de la
puntuación de cambio, calculada con centroides tonales o con perfiles de
clases de altura. El umbral y la distancia mínima entre picos se eligen en
los grupos de entrenamiento. Como referencias se usan los cambios anotados
y un segmento por pulso. La medida principal es la proporción del tiempo
anotado en que la fundamental y el tipo son correctos; la segmentación se
mide con la distancia de Hamming direccional, que separa la
sobresegmentación de la infrasegmentación \citep{raffel2014}. Las
hipótesis se fijaron antes de la ejecución: la segmentación con el
centroide tonal daría más acierto que la de clases de altura, y el
reconocedor con Tonnetz no quedaría más de medio punto por debajo de la
red sencilla.

La primera hipótesis no se cumple en Mozart. Con el centroide tonal el
acierto sube solo 0{,}25 puntos con el Tonnetz y 0{,}39 con la red
sencilla, y la ventaja aparece en dos y tres de los cinco grupos, cuando
se pedían cuatro. En el corpus romántico, con los modelos entrenados en
Mozart, la mejora es de 1{,}3 y 1{,}2 puntos y se da en los cinco grupos.
La segunda hipótesis se cumple: con el centroide tonal, el Tonnetz queda
0{,}10 puntos por encima de la red sencilla en Mozart y 0{,}35 por debajo
en el corpus romántico, siempre dentro del margen, aunque en este corpus
queda por debajo en los cinco grupos. El Tonnetz no mejora el
reconocimiento.

Con los límites anotados se acierta el 83\,\% del tiempo en Mozart y el
75\,\% en el corpus romántico. Con la segmentación por centroides tonales
el acierto baja al 56\,\% y al 52\,\%. Un resultado que no se había
previsto es que un segmento por pulso funciona mejor que los dos
detectores, con un 63\,\% en Mozart y un 57\,\% en el corpus romántico. La
explicación que sigue es posterior al resultado. El umbral se eligió para
equilibrar la sobresegmentación y la infrasegmentación, y deja menos
segmentos que acordes anotados. Cuando dos acordes caen en el mismo
segmento, uno de los dos queda mal. Partir un acorde en varios pulsos, en
cambio, apenas cuesta, porque cada parte puede reconocerse bien. El
equilibrio entre los dos errores no es, por tanto, el mejor criterio para
elegir el umbral si lo que se busca es acertar los acordes.

La ventana de una negra se tomó del experimento anterior, que usaba
todos los grupos de Mozart, incluidos los que aquí se evalúan. Los
reconocedores se entrenan con los acordes anotados y no con segmentos
detectados. Con cinco grupos solo hay cinco diferencias por comparación.
```
