# Linear probes

A logistic regression per label type on the stored embeddings of `open_clip:ViT-L-14-quickgelu/openai@longest`, fitted on labeled images of the `probe_train` role and scored on the `dev` role. The encoder is not trained. `labels per class` is an upper limit: a class with fewer labeled images contributes all it has. Each limit is drawn 5 times with different random samples; the full set is fitted once.

The L2 strength of every probe is chosen among 8 values by 3-fold cross-validation inside its own training sample, so no `dev` label takes part in fitting a probe or in choosing its strength from that list. The list itself, the encoder and the prompt set are settings of the experiment and were fixed by someone who had seen `dev` scores; the notes at the end say how. The zero-shot row uses prompt set `v5`, whose wording was chosen on these same `dev` images; that favours the zero-shot row.

Inputs are the stored unit-length embeddings, not standardised per coordinate. The solver is L-BFGS with a gradient threshold of 0.0001, run with 8 threads; a fit that the solver does not declare finished within 5,000 iterations stops the run. Cells with several runs give the mean and, in brackets, the lowest and highest run.

## `weather` (8,843 scored images)

| labels per class | labels used | runs | accuracy % | macro F1 % | L2 strength chosen |
| --- | --- | --- | --- | --- | --- |
| zero-shot (`v5`) | 0 | 1 | 71.04 | 46.07 |  |
| 50 | 300 | 5 | 55.23 (52.67 to 57.27) | 46.41 (44.74 to 47.11) | 0.1 (4 of 5), 0.01 (1 of 5) |
| 200 | 1,130 | 5 | 64.08 (63.37 to 64.85) | 52.44 (51.83 to 53.00) | 0.1 (5 of 5) |
| 1,000 | 5,130 | 5 | 71.32 (70.37 to 72.07) | 56.56 (55.56 to 57.19) | 0.1 (5 of 5) |
| all | 61,865 | 1 | 81.99 | 62.04 | 0.01 |

## `timeofday` (9,965 scored images)

| labels per class | labels used | runs | accuracy % | macro F1 % | L2 strength chosen |
| --- | --- | --- | --- | --- | --- |
| zero-shot (`v5`) | 0 | 1 | 91.51 | 82.12 |  |
| 50 | 150 | 5 | 83.33 (80.20 to 86.78) | 74.31 (71.57 to 77.24) | 0.01 (2 of 5), 0.001 (2 of 5), 1e-05 (1 of 5) |
| 200 | 600 | 5 | 88.35 (87.94 to 88.78) | 79.60 (79.15 to 79.96) | 0.1 (5 of 5) |
| 1,000 | 3,000 | 5 | 89.38 (88.76 to 89.93) | 81.04 (80.44 to 81.60) | 1 (3 of 5), 0.1 (2 of 5) |
| all | 69,860 | 1 | 93.67 | 83.28 | 1e-05 |

## `scene` (9,947 scored images)

| labels per class | labels used | runs | accuracy % | macro F1 % | L2 strength chosen |
| --- | --- | --- | --- | --- | --- |
| zero-shot (`v5`) | 0 | 1 | 73.12 | 47.66 |  |
| 50 | 277 | 5 | 65.36 (60.06 to 67.42) | 46.23 (40.80 to 50.41) | 0.1 (3 of 5), 0.01 (1 of 5), 0.001 (1 of 5) |
| 200 | 956 | 5 | 70.61 (69.35 to 71.45) | 56.38 (55.45 to 56.91) | 0.1 (5 of 5) |
| 1,000 | 3,534 | 5 | 72.32 (70.17 to 73.69) | 63.62 (61.85 to 65.36) | 0.1 (4 of 5), 0.01 (1 of 5) |
| all | 69,633 | 1 | 79.42 | 74.12 | 1e-05 |

## Mean macro F1 over the label types

| labels per class | mean macro F1 % |
| --- | --- |
| zero-shot (`v5`) | 58.62 |
| 50 | 55.65 (54.27 to 57.88) |
| 200 | 62.81 (62.66 to 62.92) |
| 1,000 | 67.07 (66.45 to 67.96) |
| all | 73.15 |

Run number `s` uses seed `s` for every label type, and the mean is taken per run before averaging over runs.

## F1 per class in % (mean over runs)

### `weather`

| class | dev images | probe_train labels | zero-shot | 50 | 200 | 1,000 | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 5,346 | 37,412 | 83.44 | 65.82 | 73.54 | 80.30 | 90.27 |
| overcast | 1,239 | 8,783 | 44.36 | 46.36 | 60.07 | 65.62 | 69.24 |
| partly cloudy | 738 | 4,886 | 23.20 | 33.48 | 36.20 | 42.79 | 44.81 |
| rainy | 738 | 5,083 | 58.61 | 61.57 | 68.04 | 69.25 | 75.95 |
| snowy | 769 | 5,571 | 56.60 | 68.97 | 73.20 | 73.98 | 78.61 |
| foggy | 13 | 130 | 10.26 | 2.26 | 3.61 | 7.41 | 13.33 |

### `timeofday`

| class | dev images | probe_train labels | zero-shot | 50 | 200 | 1,000 | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| daytime | 5,258 | 36,799 | 92.57 | 83.98 | 89.11 | 90.17 | 94.60 |
| night | 3,929 | 28,028 | 98.24 | 97.17 | 98.12 | 98.19 | 98.53 |
| dawn/dusk | 778 | 5,033 | 55.55 | 41.78 | 51.58 | 54.75 | 56.73 |

### `scene`

| class | dev images | probe_train labels | zero-shot | 50 | 200 | 1,000 | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| city street | 6,112 | 43,580 | 81.16 | 71.29 | 75.73 | 76.83 | 84.68 |
| highway | 2,499 | 17,414 | 71.44 | 68.79 | 72.99 | 73.36 | 73.99 |
| residential | 1,253 | 8,105 | 48.58 | 49.95 | 56.77 | 58.73 | 60.91 |
| parking lot | 49 | 378 | 35.10 | 26.99 | 26.18 | 37.91 | 63.64 |
| tunnel | 27 | 129 | 29.09 | 28.57 | 41.72 | 65.44 | 81.48 |
| gas stations | 7 | 27 | 20.59 | 31.77 | 64.90 | 69.44 | 80.00 |

## Where the difference to zero-shot comes from

Macro F1 gives every class one vote, so a class with a handful of `dev` images moves it as much as one with thousands. Each cell is the class's F1 with the probe minus its zero-shot F1, divided by the number of classes that occur among the `dev` images: its share, in percentage points, of the difference in macro F1 in the last row.

### `weather`

| class | dev images | 50 | 200 | 1,000 | all |
| --- | --- | --- | --- | --- | --- |
| clear | 5,346 | -2.94 | -1.65 | -0.52 | +1.14 |
| overcast | 1,239 | +0.33 | +2.62 | +3.54 | +4.15 |
| partly cloudy | 738 | +1.71 | +2.17 | +3.27 | +3.60 |
| rainy | 738 | +0.49 | +1.57 | +1.77 | +2.89 |
| snowy | 769 | +2.06 | +2.77 | +2.90 | +3.67 |
| foggy | 13 | -1.33 | -1.11 | -0.47 | +0.51 |
| macro F1, probe minus zero-shot |  | +0.34 | +6.37 | +10.49 | +15.96 |

### `timeofday`

| class | dev images | 50 | 200 | 1,000 | all |
| --- | --- | --- | --- | --- | --- |
| daytime | 5,258 | -2.86 | -1.15 | -0.80 | +0.68 |
| night | 3,929 | -0.36 | -0.04 | -0.02 | +0.10 |
| dawn/dusk | 778 | -4.59 | -1.32 | -0.26 | +0.39 |
| macro F1, probe minus zero-shot |  | -7.81 | -2.52 | -1.09 | +1.16 |

### `scene`

| class | dev images | 50 | 200 | 1,000 | all |
| --- | --- | --- | --- | --- | --- |
| city street | 6,112 | -1.64 | -0.90 | -0.72 | +0.59 |
| highway | 2,499 | -0.44 | +0.26 | +0.32 | +0.43 |
| residential | 1,253 | +0.23 | +1.37 | +1.69 | +2.06 |
| parking lot | 49 | -1.35 | -1.49 | +0.47 | +4.76 |
| tunnel | 27 | -0.09 | +2.10 | +6.06 | +8.73 |
| gas stations | 7 | +1.86 | +7.39 | +8.14 | +9.90 |
| macro F1, probe minus zero-shot |  | -1.43 | +8.72 | +15.96 | +26.46 |

## How much the numeric conditions matter

The same probes were fitted once more with 1 thread instead of 8 threads in the numeric libraries. A regularised logistic regression has one optimum, so two runs that reached it would agree up to rounding in the last step. Where the rows below differ, the solver stopped short of it, at a point that depends on rounding along the way. Such differences come on top of the spread over samples. One second run shows that they exist and roughly how large they are; it does not bound them.

| label type | labels per class | probes | with another confusion matrix | with another strength | mean macro F1 %, this run | other run | difference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `weather` | 50 | 5 | 0 | 0 | 46.41 | 46.41 | +0.00 |
| `weather` | 200 | 5 | 5 | 0 | 52.44 | 52.44 | -0.00 |
| `weather` | 1,000 | 5 | 5 | 0 | 56.56 | 56.75 | -0.19 |
| `weather` | all | 1 | 1 | 1 | 62.04 | 62.46 | -0.43 |
| `timeofday` | 50 | 5 | 0 | 0 | 74.31 | 74.31 | +0.00 |
| `timeofday` | 200 | 5 | 3 | 0 | 79.60 | 79.62 | -0.02 |
| `timeofday` | 1,000 | 5 | 2 | 0 | 81.04 | 81.03 | +0.00 |
| `timeofday` | all | 1 | 1 | 1 | 83.28 | 83.19 | +0.09 |
| `scene` | 50 | 5 | 0 | 0 | 46.23 | 46.23 | +0.00 |
| `scene` | 200 | 5 | 5 | 0 | 56.38 | 56.41 | -0.03 |
| `scene` | 1,000 | 5 | 5 | 0 | 63.62 | 63.85 | -0.23 |
| `scene` | all | 1 | 1 | 1 | 74.12 | 70.46 | +3.66 |

## What these numbers are and are not

- They are `dev` numbers. The test role has not been evaluated.
- A sample with a limit per class is balanced as far as the data allows, while the `dev` images have the natural, very unequal class shares. A probe fitted on a balanced sample can be expected to predict rare classes more readily than they occur, at a cost in accuracy; the rows with a limit do have lower accuracy than `all`, but no run here separates that cause from the others. No class weighting or prior correction is applied. A class with fewer labeled images than the limit stays at what it has, so the class shares also differ from one limit to the next, and no row isolates the effect of balance from the effect of size.
- The row `all` differs from the rows above it in two ways at once: it has more labels, and its training images have the natural class shares. The step from the largest limit to `all` therefore does not show what more labels alone would add.
- `labels used` counts the labels a probe was fitted on, not what it costs to get them. The samples are drawn from a pool that is already labeled, so the images of a rare class can be picked out. Someone going through the labeled `probe_train` images of a label type in random order would on average have seen k (N + 1) / (K + 1) of the N images when the k-th of a class with K members turns up. For a limit of 50 and the rarest class of each label type: `weather` foggy (130 of 61,865): 50 after about 23,613 images; `timeofday` dawn/dusk (5,033 of 69,860): 50 after about 694 images; `scene` gas stations (27 of 69,633): all 27, fewer than the limit, after about 67,147 images.
- The spread over runs reflects which images were drawn and how the folds fell; one seed sets both, and run number `s` uses seed `s` everywhere. It is the lowest and highest of 5 runs, not an interval, and it does not include the sampling variation of the `dev` images. No interval for a probe or for its difference to zero-shot is computed here.
- The strengths tried were 10, 1, 0.1, 0.01, 0.001, 0.0001, 1e-05, 1e-06. No probe chose the first or last of them.
- The list of strengths first ended at 1. In the first complete run four of the five `timeofday` probes at a limit of 1,000 chose 1, the strongest value then offered, so 10 was added and every probe was fitted again. The `dev` scores of the first run had been seen by then. What prompted the change was that boundary, which depends on training folds only; no probe chose 10, and the tables of the second run were compared with those of the first and are the same. The first run's files are not kept in the repository.
- Before this procedure was written, three probes on all `scene` labels with hand-picked strengths were scored on `dev` while fits were being timed. Those scores were not used to set anything here.
- The fits stop short of the optimum. When a run with 1 thread turned out to differ from the run with 8, single fits were repeated once with a tighter threshold and 64-bit inputs, using a throwaway script that is not in the repository and kept no solver diagnostics. For `scene` at a limit of 1,000 (strength 0.1), 33 of the 9,947 `dev` predictions differed from those of a fit with threshold 1e-8 and 64-bit inputs, on which 1 and 8 threads agreed for every image. For `scene` on all labels (strength 0.001), 223 predictions differed, and that tighter fit took 11,729 iterations and 712 s instead of 236 iterations and 8 s; at strength 0.000001 the solver stopped at its limit of function evaluations. The trials changed threshold and precision together, so they do not say which of the solver's stopping rules ends the 32-bit fits. They give the cost of single fits; the cost of running all of them to the optimum was not measured, but one full-set fit at 12 minutes, 25 fits per probe and the weakest strengths not finishing put it out of reach, and the threshold was left at the library's default. No `dev` score was looked at in these trials, only whether predictions agreed.
- These dev results use the 69,999 eligible training images before removal of undefined labels. The training JPEG duplicated in the test split is excluded before sampling or cross-validation. The archived test evaluation predates this change.
- This run used numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0, threadpoolctl 3.8.0 and these thread pools: openblas 0.3.31.dev: 8 threads; openblas 0.3.34.237.2: 8 threads; openmp unversioned: 8 threads.
