# Model selection

Zero-shot labeling of the `dev` role (10,000 images) with prompt set `v5`: 5 to 10 prompts per class, averaged, the same for every candidate. Images whose ground truth is `undefined` are excluded per label type. The run that wrote this report read labels of the `dev` and `probe_train` roles only.

`resize` is how the 1280x720 frame is made square: `shortest` crops the centre, `squash` distorts the whole frame, `longest` pads it.

## Macro F1 in % (unweighted mean over classes)

| model | resize | dim | weather | timeofday | scene | mean | images/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ViT-L-14-quickgelu (openai) | longest | 768 | 46.07 | 82.12 | 47.66 | 58.62 | n/a |
| ViT-L-14-quickgelu (openai) | squash | 768 | 42.93 | 83.02 | 46.18 | 57.38 | 167.10 |
| ViT-L-14-quickgelu (openai) | shortest | 768 | 43.09 | 82.86 | 42.63 | 56.19 | 167.70 |
| ViT-SO400M-14-SigLIP2 (webli) | squash | 1,152 | 39.79 | 73.35 | 46.69 | 53.28 | 156.60 |
| ViT-SO400M-14-SigLIP2 (webli) | shortest | 1,152 | 38.51 | 72.25 | 46.15 | 52.30 | 150.40 |
| ViT-SO400M-14-SigLIP2 (webli) | longest | 1,152 | 37.80 | 73.45 | 44.71 | 51.99 | 154.10 |
| ViT-B-16-SigLIP2-256 (webli) | squash | 768 | 37.51 | 67.84 | 45.33 | 50.23 | 222.60 |
| ViT-B-16-SigLIP2-256 (webli) | shortest | 768 | 35.65 | 67.61 | 44.17 | 49.14 | 225.90 |
| ViT-B-16-SigLIP2-256 (webli) | longest | 768 | 33.88 | 67.36 | 43.77 | 48.34 | 227.80 |

Candidates are ranked by the `mean` column: macro F1 averaged over the three label types. The rule is part of the code that writes this report. Macro F1 is used rather than accuracy because the classes are very unequal in size and the rare ones matter here. It averages over the classes that occur in the ground truth being scored.

## How far ahead is the first row? (1,000 paired bootstrap resamples)

Mean macro F1 of `ViT-L-14-quickgelu (openai)` with `longest` minus that of each other candidate, in percentage points, with a 95% interval. Both candidates are scored on the same resampled images in every round. `separated` says whether the interval excludes zero.

| compared with | resize | difference | 95% interval | separated |
| --- | --- | --- | --- | --- |
| ViT-L-14-quickgelu (openai) | squash | 1.24 | 0.47 to 2.08 | yes |
| ViT-L-14-quickgelu (openai) | shortest | 2.43 | 1.54 to 3.38 | yes |
| ViT-SO400M-14-SigLIP2 (webli) | squash | 5.34 | 4.54 to 6.18 | yes |
| ViT-SO400M-14-SigLIP2 (webli) | shortest | 6.32 | 5.33 to 7.34 | yes |
| ViT-SO400M-14-SigLIP2 (webli) | longest | 6.63 | 5.68 to 7.51 | yes |
| ViT-B-16-SigLIP2-256 (webli) | squash | 8.39 | 7.38 to 9.43 | yes |
| ViT-B-16-SigLIP2-256 (webli) | shortest | 9.47 | 8.40 to 10.56 | yes |
| ViT-B-16-SigLIP2-256 (webli) | longest | 10.28 | 9.23 to 11.37 | yes |

These intervals are exploratory. The reference row was picked as the best of 9 on these same images, which the intervals do not account for, and they are not corrected for making 8 comparisons at once; an interval that only just excludes zero is weak evidence. They describe sampling variation of the images only: a different prompt wording could move every number in this report, and by a different amount for each model. In a resample that happens to contain no image of a very rare class, that class is left out of the macro average for that resample.

## Accuracy in %

| model | resize | weather | timeofday | scene | mean |
| --- | --- | --- | --- | --- | --- |
| ViT-L-14-quickgelu (openai) | longest | 71.04 | 91.51 | 73.12 | 78.56 |
| ViT-L-14-quickgelu (openai) | squash | 64.40 | 92.52 | 73.61 | 76.85 |
| ViT-L-14-quickgelu (openai) | shortest | 65.05 | 92.56 | 72.71 | 76.77 |
| ViT-SO400M-14-SigLIP2 (webli) | squash | 49.85 | 92.30 | 74.02 | 72.06 |
| ViT-SO400M-14-SigLIP2 (webli) | shortest | 50.84 | 91.92 | 73.57 | 72.11 |
| ViT-SO400M-14-SigLIP2 (webli) | longest | 57.42 | 92.33 | 72.66 | 74.14 |
| ViT-B-16-SigLIP2-256 (webli) | squash | 58.53 | 91.63 | 72.65 | 74.27 |
| ViT-B-16-SigLIP2-256 (webli) | shortest | 57.39 | 91.59 | 70.53 | 73.17 |
| ViT-B-16-SigLIP2-256 (webli) | longest | 57.86 | 91.49 | 70.15 | 73.17 |

Majority-class baseline accuracy, the same for every model: `weather` 60.45% (always `clear`), `timeofday` 52.76% (always `daytime`), `scene` 61.45% (always `city street`).

`images/s` is the end-to-end rate (JPEG decoding, resizing, model, writing) of an extraction run that encoded every image of the store, as that run recorded it; `n/a` where no single run did. Recorded precision: fp16. GPUs named by any run that touched these stores: NVIDIA GeForce RTX 4090. The clock starts before the image-loading processes are launched, so the rate includes their start-up time. It is an indication for choosing a model, not a benchmark.
