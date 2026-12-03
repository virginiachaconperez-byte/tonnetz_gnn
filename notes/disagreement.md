# Analyst disagreement and Tonnetz ambiguity

Question: where two published harmonic analyses of the same movement give
different chords, is the music more ambiguous on the Tonnetz than by plain
pitch-class template matching?

## Result

H4 is rejected. In the main group (72 pairs, 67 movements, 22,784 aligned
positions), Tonnetz ambiguity and template ambiguity predict a different root
about equally well, and the Tonnetz score is slightly worse:

| Score | AUC, different root | AUC, different pitch set |
|---|---:|---:|
| Tonnetz margin | 0.636 [0.620, 0.654] | 0.646 [0.630, 0.662] |
| Template margin | 0.644 [0.625, 0.664] | 0.655 [0.638, 0.672] |
| Recogniser entropy (exploratory) | 0.707 [0.677, 0.737] | 0.692 [0.669, 0.715] |
| Tonnetz minus template | −0.008 [−0.018, 0.001] | −0.009 [−0.017, −0.002] |

Brackets are 95% percentile intervals from 2,000 bootstrap resamples of
movements. The pre-registered test was the root column, and its interval for
the difference includes zero while its point estimate is negative. For pitch
sets the template score is better, with an interval below zero.

Per pair (AUC for a different root; difference Tonnetz minus template):

| Pair | Movements | Positions | Root differs | Tonnetz | Template | Entropy | Difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mozart DCML vs DT | 44 | 12,633 | 8.8% | 0.655 | 0.668 | 0.751 | −0.013 [−0.029, 0.003] |
| Beethoven DCML vs DT | 15 | 5,163 | 16.8% | 0.646 | 0.648 | 0.695 | −0.001 [−0.015, 0.014] |
| Beethoven DCML vs BPS | 13 | 4,988 | 19.6% | 0.620 | 0.628 | 0.662 | −0.008 [−0.031, 0.006] |
| Chopin DCML vs DT* | 22 | 3,716 | 15.6% | 0.552 | 0.572 | 0.654 | −0.020 [−0.059, 0.009] |
| Corelli DCML vs DT* | 45 | 4,748 | 12.1% | 0.579 | 0.586 | 0.629 | −0.007 [−0.027, 0.010] |

\*Secondary pairs: their second analysis is credited to "Dmitri Tymoczko and
his computer", so it may be edited machine output and not an independent
reading.

Both ambiguity scores sit well above 0.5, so analysts do disagree more where
the notes fit two triads about equally well. Measuring that fit on the
Tonnetz adds nothing over counting matching pitch classes. The recogniser's
entropy predicts disagreement better than either score. That comparison was
not pre-registered, and the recogniser learned from DCML labels of other
Mozart movements, so part of its lead may come from learning where DCML's own
labelling is unsure.

## Follow-up: replication and a post-hoc check

The hypothesis for this step (H4b) was written into the script docstring
after H4 failed and before the new pairs were run. Two more groups take their
notes from scores read with music21 instead of DCML tables:

- TAVERN: Mozart and Beethoven variation sets, each analysed by two TAVERN
  encoders (A and B), so the two analyses are independent by design.
- Bach chorales: the When in Rome analysis (Tymoczko for 79 of the 100,
  other analysts for the rest) against the Bach Chorales Melody-Harmony
  corpus (BCMH).

The first follow-up run had a flaw that code review found: for scores, the
alignment check compared chord onsets with note onsets, and notes start on
almost every beat, so it also passed scores whose bars were shifted. A direct
test showed that in 10 of 26 TAVERN sets the first analysis fitted the notes
no better at the true timing than one or two beats off (the share of sounding
activity on its chord tones was about 0.45-0.5 either way; DCML pairs give
about 0.9 against 0.45). The likely cause is bar numbering that differs
between the analysis and the score. The fixed rule, now in the docstring,
keeps a score pair only if that share is at least 0.1 higher with the true
bars than with bars moved by one or two quarter notes. It excludes 10 TAVERN
sets (K455, K501, Op. 34, WoO 66, 68, 70, 72, 73, 75, 77) and 12 chorales.
The first run's numbers stay in `outputs/disagreement-followup` and should not
be cited.

With the fit check (`outputs/disagreement-followup-fit`), H4b is rejected in
both groups:

| Group | Pairs | Positions | Root differs | Tonnetz | Template | Entropy | Tonnetz minus template |
|---|---:|---:|---:|---:|---:|---:|---:|
| TAVERN | 14 | 6,136 | 6.0% | 0.620 | 0.631 | 0.685 | −0.012 [−0.044, 0.007] |
| Bach chorales | 88 | 4,830 | 3.1% | 0.553 | 0.564 | 0.614 | −0.011 [−0.030, 0.005] |

The first run gave the same verdict (−0.013 [−0.031, 0.003] and −0.014
[−0.032, 0.002]). In every group of the study the Tonnetz score's AUC for a
different root is at or below the template score's.

Post-hoc check, labelled as such in the docstring: two plain scores, the
number of sounding pitch classes and the position's length. Both come out
below 0.5, meaning short positions with few notes are the ones analysts
disagree on:

| Group | Pitch classes | Length | Entropy |
|---|---:|---:|---:|
| main | 0.402 | 0.359 | 0.707 |
| TAVERN | 0.375 | 0.225 | 0.685 |
| Bach chorales | 0.479 | 0.391 | 0.614 |

Read the other way, length predicts root disagreement with an AUC of 0.64
(main), 0.78 (TAVERN) and 0.61 (chorales), as well as or better than either
margin score. Part of this is built into the method: a position is cut
wherever either analyst starts a chord, so where one analyst hears an extra
change the position is short and the roots differ. Length therefore measures
disagreement about where the harmony changes, more than ambiguity. Entropy
beats length in the main group (0.707 against 0.641) but not in TAVERN (0.685
against 0.775). Part of what the margin scores pick up may also be short
positions with few notes; a check within positions of similar length would
settle that and has not been run.

Run (same script):

```sh
PYTHONPATH=src .venv/bin/python scripts/disagreement.py --output outputs/disagreement-followup-fit
```

The first five pairs give the same numbers as in `outputs/disagreement`. The
script now also needs `data/raw/tavern/` (score files from TAVERN's GitHub
repository, fetched through the links in When in Rome's `remote.json`;
CC BY-SA 4.0). Sixteen Beethoven links named `.krn` serve MusicXML in UTF-16
and were saved as `.xml`; WoO 76's link returns 404. Further exclusions:
WoO 76 (no score), K353 (music21 cannot read the kern file) and WoO 64 (fewer
than 90% of analysis A's chord changes fall on a note onset). The chorale
scores come from the music21 corpus. BCMH states no licence.

## Method

`scripts/disagreement.py` (hypotheses and every setting in its docstring,
written before the first real run). Run:

```sh
PYTHONPATH=src .venv/bin/python scripts/disagreement.py --output outputs/disagreement
```

- Data: When in Rome, revision `1c61fe41b8c2910296d7d2bcbf6476c7c1f2fe35`,
  cloned to `data/raw/when-in-rome`. RomanText read with music21 10.5.2 (newly
  installed in `.venv`). Notes from the local DCML note tables.
- Pairs: the DCML analysis against `analysis_DT.txt` (Mozart: theorists such
  as Byros, Latham and Wallace, collected by Tymoczko; Beethoven: Tymoczko) and
  against the BPS-FH analysis (Chen and Su) for Beethoven first movements.
- Alignment: RomanText bar and beat mapped to DCML `quarterbeats` through the
  measures table; onsets rounded to 1/48 of a quarter note. A pair is kept only
  if at least 90% of the DCML conversion's chord changes fall on a local DCML
  harmony onset; every kept pair reached at least 96.6%.
- Positions: every chord onset of either analysis where both have a chord,
  lasting until the next onset; positions without sounding notes are dropped.
- Disagreement: different root (primary) or different pitch-class set.
- Scores: the negative margin between the best and second-best of the 24
  major and minor triads, by mean Tonnetz distance from the sounding notes
  (Tonnetz) or by cosine similarity to the triad template (template); and the
  entropy of the two-layer directional Tonnetz recogniser from
  `scripts/recognition.py`, cross-fitted so no Mozart movement is scored by a
  model trained on it.
- Uncertainty: piece-level bootstrap (2,000 resamples of movements; both
  Beethoven pairs of a movement stay together).
- Smoke test: `--epochs 1 --resamples 20` first.

Changed after the smoke run (also recorded in the docstring): the alignment
check first counted a chord restated at the start of each bar as a new onset,
while the DCML table holds it as one chord, so 25 pairs with long chords
failed it. The check now counts only chord changes. Because the Tonnetz and
template scores need no training, the smoke run had already shown their final
AUCs; the fix changed only which pairs pass the alignment check. No setting
of the scores or of the test changed.

Excluded movements: K284 (all movements) and the Romantic test group (7 Chopin
mazurkas, 4 Beethoven pairs with DT, 3 with BPS), held out by project rule;
13 analyses music21 cannot read (Mozart K280-3, K281-2, K283-3, K311-2;
Beethoven BPS 08-1, 09-1, 21-1, 24-1, 32-1; Beethoven DT 17-3, 21-1; Corelli
op01n02d, op01n10e); Corelli op01n07c, whose DCML table the project's harmony
reader rejects; and Chopin BI140, BI16-1, BI16-2, BI73, whose two analyses
differ in root almost everywhere (not the same music, or not the same
numbering).

Not used: Bach's Well-Tempered Clavier has a single human analysis per
prelude or fugue in When in Rome (the other file is AugmentedNet output,
trained on this corpus). TAVERN variations and Bach chorales have two analyses
but need scores and are left for later.

Outputs: `outputs/disagreement/summary.json` (all AUCs, intervals, excluded
pieces, per-pair alignment rates) and `outputs/disagreement.log`.
Test: `tests/test_disagreement.py`.

## Licences

When in Rome's new content and conversions: CC BY-SA 4.0. DCML analyses and
note tables: CC BY-NC-SA 4.0. BPS-FH repository: GPL-3.0. Tymoczko's
analyses: no licence stated in the repository. Used locally for research; no
data or derived tables are redistributed.

## Literature

Focused check (Crossref, OpenAlex, arXiv, TISMIR pages; general web search
was unavailable, so coverage is partial). Crossref confirms the details of the
first four; claims about content come from abstracts unless noted.

- Koops et al. (2019), "Annotator subjectivity in harmony annotations of
  popular music", *Journal of New Music Research*, doi:10.1080/09298215.2019.1613436.
  Four experts on 50 songs; agreement falls as chord labels get more detailed.
- Selway et al. (2020), "Explaining harmonic inter-annotator disagreement using
  Hugo Riemann's theory of 'harmonic function'", *JNMR*,
  doi:10.1080/09298215.2020.1716811. Closest prior work: it explains
  disagreements by the relation between the competing labels (pitch-class
  overlap or shared function), after the fact; it does not predict where
  disagreement occurs from the notes.
- Ni et al. (2013), "Understanding effects of subjectivity in measuring chord
  estimation accuracy", *IEEE TASLP*, doi:10.1109/TASL.2013.2280218.
  Attributes annotator subjectivity partly to ambiguous harmonic structure.
- Gotham et al. (2023), "When in Rome: a meta-corpus of functional harmony",
  *TISMIR* 6(1), doi:10.5334/tismir.165. Gives no agreement statistics between
  the analyses it collects.
- Devaney et al. (2015), TAVERN, ISMIR, doi:10.5281/zenodo.1417497 (full text
  read by the checking agent): two annotators per piece, no agreement statistic.
- Weiß, Schreiber and Müller (2020), local key estimation across annotators,
  *IEEE/ACM TASLP*, doi:10.1109/TASLP.2020.3030485: model errors often fall
  where annotators disagree on the key.

Within these limits, no work was found that uses Tonnetz distance, template
margins or model entropy computed from the notes to predict where Roman
numeral analysts disagree. Any novelty claim should be modest and
cite Selway et al. (2020) beside it. Not checked: full texts of the journal articles, Google
Scholar, ISMIR 2024-2026 proceedings.

## Limits

- Second analyses may have started from an existing one (When in Rome invites
  using analyses as templates), which would lower disagreement and bias it
  towards places the second analyst actively changed.
- Disagreement on root does not separate different hearings from different
  conventions: a `viio7` that another analyst calls a dominant ninth without
  its root counts as a different root, though both hear a dominant.
- Positions within a movement are not independent; the bootstrap resamples
  whole movements for that reason.
- Only major and minor triads are used as candidates in both margin scores.
- Position length is confounded with disagreement (see the follow-up), and
  the margin scores were not checked within positions of equal length.

## Proposed README text

### Analyst disagreement

`scripts/disagreement.py` compares two published harmonic analyses of the
same movements from [When in Rome](https://github.com/MarkGotham/When-in-Rome)
(DCML against Tymoczko's collection for Mozart and Beethoven, and DCML against
BPS-FH for Beethoven), aligned by bar and beat with the DCML note tables. It
tests whether Tonnetz ambiguity (the margin between the two triads nearest the
sounding notes on the Tonnetz) predicts where the analyses give different
roots better than pitch-class template matching does. It does not: the AUCs
are 0.636 and 0.644 (difference −0.008, 95% interval [−0.018, 0.001]) over
22,784 positions in 67 movements. The chord recogniser's entropy reaches 0.707
(exploratory). The same holds for the TAVERN variations (two independent
encoders) and the Bach chorales (When in Rome against BCMH). A post-hoc check
shows short positions are the strongest sign of disagreement: analysts often
differ on where a chord changes. It needs music21, the When in Rome clone in
`data/raw/when-in-rome` and the TAVERN scores in `data/raw/tavern`.

## Proposed report text (Spanish)

```latex
\subsection{Desacuerdo entre analistas}

Dos análisis armónicos de la misma obra no siempre coinciden, y es
razonable pensar que discrepan donde la música es ambigua. Queríamos saber
si el Tonnetz mide esa ambigüedad mejor que una comparación directa de las
clases de altura. Para comprobarlo usamos When in Rome \citep{gotham2023}, que reúne
varios análisis en números romanos de los mismos movimientos. Comparamos los
análisis de DCML con los de la colección de Tymoczko en 44 movimientos de
sonatas de Mozart y 15 de Beethoven, y con los de BPS-FH en 13 primeros
movimientos de Beethoven. Los análisis se alinearon por compás y parte con las
tablas de notas de DCML, lo que dio 22\,784 posiciones.

En cada posición calculamos dos medidas de ambigüedad a partir de las notas
que suenan: la diferencia entre las dos tríadas mayores o menores más
cercanas en el Tonnetz y la diferencia entre las dos plantillas de tríada
que mejor se ajustan a las clases de altura. La hipótesis, fijada antes de
ejecutar el experimento, era que la primera predeciría mejor dónde los
analistas eligen fundamentales distintas.

La hipótesis se rechaza. Las dos medidas predicen el desacuerdo por encima
del azar, con un AUC de 0{,}636 para el Tonnetz y de 0{,}644 para las
plantillas, pero el Tonnetz no aporta nada: la diferencia es de $-0{,}008$,
con un intervalo del 95\,\% de $[-0{,}018;\ 0{,}001]$ obtenido remuestreando
movimientos. Los analistas discrepan más donde las notas encajan casi igual
de bien en dos acordes, y para medirlo basta con contar las notas comunes.
La entropía del modelo de reconocimiento de acordes alcanza un AUC de
0{,}707. Esta comparación es exploratoria, y el modelo se entrenó con
etiquetas de DCML, de modo que puede haber aprendido en parte dónde duda la
propia anotación de DCML.

Repetimos la prueba con otros dos grupos, con una hipótesis fijada de
antemano: las variaciones de Mozart y Beethoven del corpus TAVERN, que dos
anotadores analizaron por separado, y los corales de Bach, con el análisis de
When in Rome frente al del corpus BCMH. El resultado es el mismo. La
diferencia entre el Tonnetz y las plantillas es de $-0{,}012$
($[-0{,}044;\ 0{,}007]$) en 14 colecciones de TAVERN y de $-0{,}011$
($[-0{,}030;\ 0{,}005]$) en 88 corales. Solo se conservaron las obras en las
que las notas encajan claramente mejor con el análisis en su sitio que
desplazadas uno o dos tiempos.

Una comprobación posterior, que no estaba prevista, apunta a otra causa. Las
posiciones cortas son las que más desacuerdo concentran: su duración predice
que las fundamentales difieren con un AUC de 0{,}64 en el grupo principal y de
0{,}78 en TAVERN, tanto o más que cualquiera de las dos medidas de
ambigüedad. Cada posición empieza donde cualquiera de los dos analistas cambia
de acorde, así que cuando uno oye un cambio que el otro no oye, la posición
resultante es breve y las fundamentales no coinciden. Buena parte del
desacuerdo está en dónde cambia la armonía, más que en qué acorde suena.
```

Bibliography entry to add (checked in Crossref): `gotham2023` = Gotham, M.,
Micchi, G., Nápoles López, N. and Sailor, M. (2023). When in Rome: a
meta-corpus of functional harmony. *Transactions of the International Society
for Music Information Retrieval*, 6(1). doi:10.5334/tismir.165. Consider
citing Selway et al. (2020) in the same paragraph.
