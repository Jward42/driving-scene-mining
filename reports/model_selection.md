# Model selection

Zero-shot labeling of the `dev` role (10,000 images) with prompt set `v0`: one prompt per class, the same for every candidate. Images whose ground truth is `undefined` are excluded per label type. The run that wrote this report read labels of the `dev` and `probe_train` roles only.

`resize` is how the 1280x720 frame is made square: `shortest` crops the centre, `squash` distorts the whole frame, `longest` pads it.

## Macro F1 in % (unweighted mean over classes)

| model | resize | dim | weather | timeofday | scene | mean | images/s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ViT-L-14-quickgelu (openai) | longest | 768 | 42.55 | 80.96 | 37.66 | 53.72 | n/a |
| ViT-L-14-quickgelu (openai) | squash | 768 | 40.52 | 81.61 | 37.11 | 53.08 | 167.10 |
| ViT-L-14-quickgelu (openai) | shortest | 768 | 40.54 | 81.53 | 35.40 | 52.49 | 167.70 |
| ViT-SO400M-14-SigLIP2 (webli) | longest | 1,152 | 35.88 | 76.06 | 40.77 | 50.90 | 154.10 |
| ViT-SO400M-14-SigLIP2 (webli) | squash | 1,152 | 36.07 | 72.25 | 42.38 | 50.23 | 156.60 |
| ViT-SO400M-14-SigLIP2 (webli) | shortest | 1,152 | 35.20 | 71.53 | 42.31 | 49.68 | 150.40 |
| ViT-B-16-SigLIP2-256 (webli) | squash | 768 | 35.54 | 72.32 | 40.47 | 49.44 | 222.60 |
| ViT-B-16-SigLIP2-256 (webli) | shortest | 768 | 33.28 | 71.44 | 38.82 | 47.85 | 225.90 |
| ViT-B-16-SigLIP2-256 (webli) | longest | 768 | 33.62 | 70.54 | 38.66 | 47.61 | 227.80 |

Candidates are ranked by the `mean` column: macro F1 averaged over the three label types. The rule is part of the code that writes this report. Macro F1 is used rather than accuracy because the classes are very unequal in size and the rare ones matter here. It averages over the classes that occur in the ground truth being scored.

## How far ahead is the first row? (1,000 paired bootstrap resamples)

Mean macro F1 of `ViT-L-14-quickgelu (openai)` with `longest` minus that of each other candidate, in percentage points, with a 95% interval. Both candidates are scored on the same resampled images in every round. `separated` says whether the interval excludes zero.

| compared with | resize | difference | 95% interval | separated |
| --- | --- | --- | --- | --- |
| ViT-L-14-quickgelu (openai) | squash | 0.64 | -0.03 to 1.37 | no |
| ViT-L-14-quickgelu (openai) | shortest | 1.23 | 0.30 to 2.31 | yes |
| ViT-SO400M-14-SigLIP2 (webli) | longest | 2.82 | 1.96 to 3.65 | yes |
| ViT-SO400M-14-SigLIP2 (webli) | squash | 3.49 | 2.56 to 4.41 | yes |
| ViT-SO400M-14-SigLIP2 (webli) | shortest | 4.04 | 2.83 to 5.25 | yes |
| ViT-B-16-SigLIP2-256 (webli) | squash | 4.28 | 2.72 to 5.68 | yes |
| ViT-B-16-SigLIP2-256 (webli) | shortest | 5.87 | 4.41 to 7.23 | yes |
| ViT-B-16-SigLIP2-256 (webli) | longest | 6.12 | 4.74 to 7.37 | yes |

These intervals are exploratory. The reference row was picked as the best of 9 on these same images, which the intervals do not account for, and they are not corrected for making 8 comparisons at once; an interval that only just excludes zero is weak evidence. They describe sampling variation of the images only: a different prompt wording could move every number in this report, and by a different amount for each model. In a resample that happens to contain no image of a very rare class, that class is left out of the macro average for that resample.

## Accuracy in %

| model | resize | weather | timeofday | scene | mean |
| --- | --- | --- | --- | --- | --- |
| ViT-L-14-quickgelu (openai) | longest | 69.70 | 91.13 | 66.18 | 75.67 |
| ViT-L-14-quickgelu (openai) | squash | 68.35 | 92.28 | 67.50 | 76.04 |
| ViT-L-14-quickgelu (openai) | shortest | 69.38 | 92.24 | 68.67 | 76.76 |
| ViT-SO400M-14-SigLIP2 (webli) | longest | 61.10 | 92.71 | 67.90 | 73.90 |
| ViT-SO400M-14-SigLIP2 (webli) | squash | 47.60 | 92.29 | 70.13 | 70.01 |
| ViT-SO400M-14-SigLIP2 (webli) | shortest | 52.04 | 92.27 | 70.42 | 71.58 |
| ViT-B-16-SigLIP2-256 (webli) | squash | 48.06 | 92.16 | 69.44 | 69.89 |
| ViT-B-16-SigLIP2-256 (webli) | shortest | 48.42 | 92.05 | 67.01 | 69.16 |
| ViT-B-16-SigLIP2-256 (webli) | longest | 53.50 | 91.88 | 67.20 | 70.86 |

Majority-class baseline accuracy, the same for every model: `weather` 60.45% (always `clear`), `timeofday` 52.76% (always `daytime`), `scene` 61.45% (always `city street`).

`images/s` is the end-to-end rate (JPEG decoding, resizing, model, writing) of an extraction run that encoded every image of the store, as that run recorded it; `n/a` where no single run did. Recorded precision: fp16. GPUs named by any run that touched these stores: NVIDIA GeForce RTX 4090. The clock starts before the image-loading processes are launched, so the rate includes their start-up time. It is an indication for choosing a model, not a benchmark.
