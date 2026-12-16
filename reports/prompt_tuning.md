# Prompt tuning

Zero-shot labeling of the `dev` role (10,000 images) with `open_clip:ViT-L-14-quickgelu/openai@longest`. Every row scores the same stored image embeddings; only the prompts differ. Images whose ground truth is `undefined` are excluded per label type. The run that wrote this report read labels of the `dev` and `probe_train` roles only.

## Versions, in the order they were written

| version | templates | phrases per class | prompts | what it changes |
| --- | --- | --- | --- | --- |
| `v0` | 1 | 1 | 15 | Baseline: one template, one short phrase per class. |
| `v1` | 5 | 1 | 75 | Template ensemble: the v0 phrases in five templates. |
| `v2` | 1 | 1 | 15 | Descriptive phrases: one template, one phrase per class that names visible cues. |
| `v3` | 5 | 2 | 150 | Template ensemble with two phrases per class: the short one of v0 and the descriptive one of v2. |
| `v4` | 5 | 1 to 2 | 110 | v3 without the descriptive phrase for the eight classes where that phrase alone scored below the short one. |
| `v5` | 5 | 1 to 2 | 130 | Weather of v3 without the descriptive phrase of foggy; time of day of v3; scene of v4. |

The prompts of one class are embedded one by one, averaged, and the mean is scaled back to unit length. Each version has its own report under `reports/prompts/` with its prompts, per-class scores and confusion matrices.

## Macro F1 in % (unweighted mean over classes)

| version | weather | timeofday | scene | mean |
| --- | --- | --- | --- | --- |
| `v0` | 42.55 | 80.96 | 37.66 | 53.72 |
| `v1` | 41.94 | 81.10 | 41.71 | 54.92 |
| `v2` | 41.00 | 80.76 | 41.27 | 54.34 |
| `v3` | 44.66 | 82.12 | 43.70 | 56.83 |
| `v4` | 46.28 | 80.14 | 47.66 | 58.03 |
| `v5` | 46.07 | 82.12 | 47.66 | 58.62 |

The freezing rule (configs/labeling.yaml) picks the highest `mean`: `v5`.

## Difference to the baseline `v0` (1,000 paired bootstrap resamples)

Macro F1 of each version minus that of the baseline, in percentage points, with a 95% interval. Both sides are scored on the same resampled images in every round. `*` marks an interval that excludes zero.

| version | weather | timeofday | scene | mean |
| --- | --- | --- | --- | --- |
| `v1` | -0.61 (-1.50 to +0.27) | +0.14 (-0.52 to +0.84) | +4.05 (+2.87 to +5.29) * | +1.19 (+0.65 to +1.78) * |
| `v2` | -1.55 (-5.15 to +1.63) | -0.20 (-1.03 to +0.74) | +3.61 (+1.92 to +5.35) * | +0.62 (-0.64 to +1.92) |
| `v3` | +2.11 (-0.85 to +4.89) | +1.16 (+0.51 to +1.83) * | +6.04 (+4.62 to +7.58) * | +3.10 (+1.99 to +4.17) * |
| `v4` | +3.73 (+2.71 to +4.76) * | -0.82 (-1.55 to -0.06) * | +10.00 (+8.43 to +11.61) * | +4.30 (+3.62 to +4.99) * |
| `v5` | +3.52 (+1.92 to +5.05) * | +1.16 (+0.51 to +1.83) * | +10.00 (+8.43 to +11.61) * | +4.89 (+4.12 to +5.66) * |

## How far ahead is `v5`?

Macro F1 of `v5` minus that of each other version, same method.

| compared with | weather | timeofday | scene | mean |
| --- | --- | --- | --- | --- |
| `v0` | +3.52 (+1.92 to +5.05) * | +1.16 (+0.51 to +1.83) * | +10.00 (+8.43 to +11.61) * | +4.89 (+4.12 to +5.66) * |
| `v1` | +4.14 (+2.60 to +5.61) * | +1.02 (+0.44 to +1.61) * | +5.95 (+5.00 to +6.93) * | +3.70 (+3.08 to +4.34) * |
| `v2` | +5.08 (+3.07 to +7.52) * | +1.36 (+0.72 to +1.99) * | +6.39 (+4.49 to +8.28) * | +4.27 (+3.29 to +5.27) * |
| `v3` | +1.41 (+0.07 to +3.25) * | +0.00 (+0.00 to +0.00) | +3.96 (+3.03 to +4.92) * | +1.79 (+1.24 to +2.42) * |
| `v4` | -0.21 (-1.69 to +1.21) | +1.98 (+1.32 to +2.68) * | +0.00 (+0.00 to +0.00) | +0.59 (+0.04 to +1.12) * |

These intervals are exploratory. The leading version was picked as the best of 6 on these same images, and later versions were written after looking at the dev results of earlier ones; the intervals account for neither, and they are not corrected for the number of comparisons. They describe sampling variation of the images only. In a resample that happens to contain no image of a very rare class, that class is left out of the macro average for that resample. A class with very few images, all of them found, shows no miss in any resample, so its uncertainty is understated. The held-out estimate for the frozen set is the one-time evaluation on the test role.

## Accuracy in %

| version | weather | timeofday | scene | mean |
| --- | --- | --- | --- | --- |
| `v0` | 69.70 | 91.13 | 66.18 | 75.67 |
| `v1` | 69.55 | 89.96 | 70.06 | 76.52 |
| `v2` | 58.18 | 90.81 | 67.99 | 72.33 |
| `v3` | 70.09 | 91.51 | 71.61 | 77.74 |
| `v4` | 71.02 | 88.94 | 73.12 | 77.69 |
| `v5` | 71.04 | 91.51 | 73.12 | 78.56 |

Majority-class baseline accuracy, the same for every version: `weather` 60.45% (always `clear`), `timeofday` 52.76% (always `daytime`), `scene` 61.45% (always `city street`).

## F1 per class in %

### `weather`

| class | images | `v0` | `v1` | `v2` | `v3` | `v4` | `v5` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 5,346 | 82.17 | 82.78 | 69.95 | 82.77 | 83.39 | 83.44 |
| overcast | 1,239 | 27.80 | 29.65 | 47.65 | 44.03 | 38.29 | 44.36 |
| partly cloudy | 738 | 13.04 | 18.09 | 18.22 | 22.92 | 30.78 | 23.20 |
| rainy | 738 | 66.56 | 65.86 | 47.97 | 59.14 | 60.64 | 58.61 |
| snowy | 769 | 49.07 | 38.58 | 60.85 | 56.60 | 47.92 | 56.60 |
| foggy | 13 | 16.67 | 16.67 | 1.35 | 2.52 | 16.67 | 10.26 |

### `timeofday`

| class | images | `v0` | `v1` | `v2` | `v3` | `v4` | `v5` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| daytime | 5,258 | 92.53 | 91.50 | 92.03 | 92.57 | 90.65 | 92.57 |
| night | 3,929 | 97.88 | 97.47 | 97.44 | 98.24 | 97.14 | 98.24 |
| dawn/dusk | 778 | 52.47 | 54.33 | 52.81 | 55.55 | 52.62 | 55.55 |

### `scene`

| class | images | `v0` | `v1` | `v2` | `v3` | `v4` | `v5` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| city street | 6,112 | 79.20 | 80.86 | 76.26 | 80.60 | 81.16 | 81.16 |
| highway | 2,499 | 60.71 | 65.88 | 71.59 | 70.99 | 71.44 | 71.44 |
| residential | 1,253 | 34.09 | 32.91 | 46.19 | 41.34 | 48.58 | 48.58 |
| parking lot | 49 | 30.94 | 32.12 | 10.28 | 20.37 | 35.10 | 35.10 |
| tunnel | 27 | 10.00 | 17.91 | 36.36 | 31.37 | 29.09 | 29.09 |
| gas stations | 7 | 11.02 | 20.59 | 6.93 | 17.50 | 20.59 | 20.59 |
