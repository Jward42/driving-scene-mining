# Triage of the zero-shot labels by confidence

Encoder `open_clip:ViT-L-14-quickgelu/openai@longest`, prompt set `v5`. A label whose confidence reaches a threshold is accepted as it is; the others would go to a person. Two numbers describe a threshold: **coverage**, the share of labels accepted, and the **accuracy of the accepted labels**. Both are counted over the images with a defined ground truth. The confidence is the largest value of `softmax(scale * cosine similarity)` with the scale fitted in the calibration step (weather 83.56, timeofday 107.45, scene 73.40).

Thresholds were chosen on the `probe_train` role for target accuracies of 90%, 95%, 99% and then applied, unchanged, to the `dev` role. Four rules are compared:

- *one threshold* for all labels of a label type, or one *per class*: a label is then accepted if its confidence reaches the threshold of the class it names, and each class has to reach the target on its own labels.
- *plain*: the lowest threshold at which the accepted labels of `probe_train` are right at least as often as the target asks. *guarded*: the lowest threshold at which the lower end of a one-sided 95% Wilson interval of that accuracy reaches the target, so that a handful of right labels is not taken as proof of a high accuracy.

Images whose ground truth is `undefined` are left out: weather: 8,134 of `probe_train`, 1,157 of `dev`; timeofday: 139 of `probe_train`, 35 of `dev`; scene: 366 of `probe_train`, 53 of `dev`. In use they would be labeled and accepted or reviewed like any other image.

## Did the thresholds chosen on one role hold on the other?

One row per rule, over the 3 label types and 3 targets. "Above" and "below" mean that the whole 95% Wilson interval of the accuracy on `dev` lies at or above, or below, the target. These are counts of what happened in this run, over pairs that share images and label types; they are not an estimate of how often a rule would hold elsewhere.

| rule | label type and target pairs | accepting any label | accuracy on dev at or above target | interval above target | interval below target |
| --- | --- | --- | --- | --- | --- |
| one threshold, plain | 9 | 7 | 3 | 1 | 2 |
| one threshold, guarded | 9 | 4 | 2 | 1 | 0 |
| per class, plain | 9 | 9 | 3 | 2 | 0 |
| per class, guarded | 9 | 7 | 4 | 2 | 0 |

## Coverage and accuracy by rule

Coverage and accuracy in percent; the interval is a 95% Wilson interval of the accuracy among the accepted labels of `dev`. "reached, not shown" means the accuracy is at or above the target but the interval reaches below it; "missed, not shown" the reverse.

### weather

Accepting every label: accuracy 71.72% on `probe_train` (61,866 labels) and 71.04% on `dev` (8,843 labels).

| target % | rule | probe_train coverage | probe_train accuracy | dev coverage | dev accuracy (95% interval) | against target |
| --- | --- | --- | --- | --- | --- | --- |
| 90 | one threshold, plain | 8.83 | 90.00 | 8.87 | 89.16 (86.79 to 91.15) | missed, not shown |
| 90 | one threshold, guarded | 4.31 | 90.96 | 4.31 | 89.24 (85.73 to 91.97) | missed, not shown |
| 90 | per class, plain | 10.82 | 90.02 | 10.48 | 89.43 (87.28 to 91.25) | missed, not shown |
| 90 | per class, guarded | 3.80 | 91.46 | 3.35 | 90.88 (87.05 to 93.66) | reached, not shown |
| 95 | one threshold, plain | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 95 | one threshold, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 95 | per class, plain | 1.21 | 95.19 | 1.12 | 92.93 (86.12 to 96.53) | missed, not shown |
| 95 | per class, guarded | 0.29 | 97.77 | 0.26 | 91.30 (73.20 to 97.58) | missed, not shown |
| 99 | one threshold, plain | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 99 | one threshold, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 99 | per class, plain | 0.22 | 99.27 | 0.24 | 95.24 (77.33 to 99.15) | missed, not shown |
| 99 | per class, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |

### timeofday

Accepting every label: accuracy 92.04% on `probe_train` (69,861 labels) and 91.51% on `dev` (9,965 labels).

| target % | rule | probe_train coverage | probe_train accuracy | dev coverage | dev accuracy (95% interval) | against target |
| --- | --- | --- | --- | --- | --- | --- |
| 90 | one threshold, plain | 100.00 | 92.04 | 100.00 | 91.51 (90.95 to 92.04) | above |
| 90 | one threshold, guarded | 100.00 | 92.04 | 100.00 | 91.51 (90.95 to 92.04) | above |
| 90 | per class, plain | 91.10 | 96.41 | 90.34 | 96.18 (95.76 to 96.56) | above |
| 90 | per class, guarded | 90.93 | 96.43 | 90.20 | 96.18 (95.77 to 96.56) | above |
| 95 | one threshold, plain | 91.89 | 95.00 | 91.70 | 94.53 (94.04 to 94.98) | below |
| 95 | one threshold, guarded | 91.32 | 95.14 | 91.12 | 94.66 (94.18 to 95.10) | missed, not shown |
| 95 | per class, plain | 90.61 | 96.50 | 89.87 | 96.25 (95.83 to 96.62) | above |
| 95 | per class, guarded | 89.96 | 96.62 | 89.17 | 96.41 (96.00 to 96.78) | above |
| 99 | one threshold, plain | 13.17 | 99.00 | 12.58 | 98.33 (97.45 to 98.90) | below |
| 99 | one threshold, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 99 | per class, plain | 40.14 | 99.00 | 39.34 | 98.95 (98.58 to 99.23) | missed, not shown |
| 99 | per class, guarded | 37.78 | 99.10 | 37.18 | 99.00 (98.63 to 99.27) | reached, not shown |

### scene

Accepting every label: accuracy 72.82% on `probe_train` (69,634 labels) and 73.12% on `dev` (9,947 labels).

| target % | rule | probe_train coverage | probe_train accuracy | dev coverage | dev accuracy (95% interval) | against target |
| --- | --- | --- | --- | --- | --- | --- |
| 90 | one threshold, plain | 19.95 | 90.00 | 20.36 | 89.63 (88.23 to 90.88) | missed, not shown |
| 90 | one threshold, guarded | 4.63 | 90.88 | 4.98 | 91.11 (88.28 to 93.31) | reached, not shown |
| 90 | per class, plain | 48.48 | 90.01 | 48.35 | 89.62 (88.73 to 90.45) | missed, not shown |
| 90 | per class, guarded | 46.48 | 90.37 | 46.26 | 89.96 (89.06 to 90.79) | missed, not shown |
| 95 | one threshold, plain | 0.01 | 100.00 | 0.01 | 100.00 (20.65 to 100.00) | reached, not shown |
| 95 | one threshold, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 95 | per class, plain | 19.58 | 95.01 | 19.54 | 94.03 (92.89 to 95.00) | missed, not shown |
| 95 | per class, guarded | 16.53 | 95.42 | 16.37 | 94.41 (93.19 to 95.43) | missed, not shown |
| 99 | one threshold, plain | 0.01 | 100.00 | 0.01 | 100.00 (20.65 to 100.00) | reached, not shown |
| 99 | one threshold, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 99 | per class, plain | 0.06 | 100.00 | 0.11 | 100.00 (74.12 to 100.00) | reached, not shown |
| 99 | per class, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |

![Accuracy of the accepted labels against coverage](figures/triage_pool.png)

The lines sweep one threshold from strict (left) to accepting everything (right), once on `probe_train` and once on `dev`; they start where 50 labels are accepted, because the accuracy of fewer labels jumps with every one of them. The markers are the per-class guarded rule on `dev`, one per target. Dashed lines mark the targets.

## Per-class thresholds of the guarded rule

Threshold chosen on `probe_train` ("none": no label of this class is accepted), and what it accepts on `dev`: number of labels and their accuracy in percent.

### weather

| predicted class | dev labels | threshold for 90% | accepted | accuracy | threshold for 95% | accepted | accuracy | threshold for 99% | accepted | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 6,565 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| overcast | 790 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| partly cloudy | 469 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| rainy | 610 | 0.907 | 112 | 91.07 | 0.966 | 23 | 91.30 | none | 0 | n/a |
| snowy | 383 | 0.763 | 184 | 90.76 | none | 0 | n/a | none | 0 | n/a |
| foggy | 26 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |

### timeofday

| predicted class | dev labels | threshold for 90% | accepted | accuracy | threshold for 95% | accepted | accuracy | threshold for 99% | accepted | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| daytime | 5,035 | 0.367 | 5,035 | 94.62 | 0.545 | 4,953 | 94.99 | none | 0 | n/a |
| night | 3,933 | 0.392 | 3,933 | 98.19 | 0.392 | 3,933 | 98.19 | 0.879 | 3,705 | 99.00 |
| dawn/dusk | 997 | 0.974 | 20 | 95.00 | none | 0 | n/a | none | 0 | n/a |

### scene

| predicted class | dev labels | threshold for 90% | accepted | accuracy | threshold for 95% | accepted | accuracy | threshold for 99% | accepted | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| city street | 5,919 | 0.690 | 3,547 | 89.79 | 0.853 | 1,479 | 94.32 | none | 0 | n/a |
| highway | 2,078 | 0.851 | 1,054 | 90.51 | 0.981 | 149 | 95.30 | none | 0 | n/a |
| residential | 1,555 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| parking lot | 196 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| tunnel | 138 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| gas stations | 61 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |

## Does the fitted scale change what is accepted?

A scale cannot change which class a label names. With more than two classes it can change which of two labels is the more confident one, because the confidence depends on all the scores of an image and not only on the gap between the best two. So thresholds chosen with another scale need not accept the same labels. The table repeats every rule with the encoder's own scale (100): thresholds chosen on `probe_train`, applied to `dev`. "Decided differently" counts the `dev` labels accepted with one scale and not with the other. Rows in which neither scale accepts anything are left out.

| label type | target % | rule | coverage, fitted scale | coverage, encoder's scale | accuracy, fitted scale | accuracy, encoder's scale | labels decided differently | % of labels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| weather | 90 | one threshold, plain | 8.87 | 9.82 | 89.16 | 88.82 | 112 | 1.27 |
| weather | 90 | one threshold, guarded | 4.31 | 6.65 | 89.24 | 89.63 | 207 | 2.34 |
| weather | 90 | per class, plain | 10.48 | 13.51 | 89.43 | 89.21 | 296 | 3.35 |
| weather | 90 | per class, guarded | 3.35 | 8.65 | 90.88 | 89.67 | 503 | 5.69 |
| weather | 95 | per class, plain | 1.12 | 0.55 | 92.93 | 93.88 | 54 | 0.61 |
| weather | 95 | per class, guarded | 0.26 | 0.27 | 91.30 | 91.67 | 1 | 0.01 |
| weather | 99 | per class, plain | 0.24 | 0.24 | 95.24 | 95.24 | 0 | 0.00 |
| timeofday | 90 | one threshold, plain | 100.00 | 100.00 | 91.51 | 91.51 | 0 | 0.00 |
| timeofday | 90 | one threshold, guarded | 100.00 | 100.00 | 91.51 | 91.51 | 0 | 0.00 |
| timeofday | 90 | per class, plain | 90.34 | 90.34 | 96.18 | 96.18 | 0 | 0.00 |
| timeofday | 90 | per class, guarded | 90.20 | 90.21 | 96.18 | 96.18 | 1 | 0.01 |
| timeofday | 95 | one threshold, plain | 91.70 | 91.67 | 94.53 | 94.55 | 3 | 0.03 |
| timeofday | 95 | one threshold, guarded | 91.12 | 91.18 | 94.66 | 94.65 | 12 | 0.12 |
| timeofday | 95 | per class, plain | 89.87 | 89.87 | 96.25 | 96.26 | 4 | 0.04 |
| timeofday | 95 | per class, guarded | 89.17 | 89.18 | 96.41 | 96.41 | 3 | 0.03 |
| timeofday | 99 | one threshold, plain | 12.58 | 13.27 | 98.33 | 98.34 | 68 | 0.68 |
| timeofday | 99 | per class, plain | 39.34 | 39.30 | 98.95 | 98.98 | 4 | 0.04 |
| timeofday | 99 | per class, guarded | 37.18 | 37.11 | 99.00 | 99.00 | 7 | 0.07 |
| scene | 90 | one threshold, plain | 20.36 | 27.12 | 89.63 | 89.58 | 673 | 6.77 |
| scene | 90 | one threshold, guarded | 4.98 | 20.22 | 91.11 | 89.96 | 1,516 | 15.24 |
| scene | 90 | per class, plain | 48.35 | 49.19 | 89.62 | 89.76 | 194 | 1.95 |
| scene | 90 | per class, guarded | 46.26 | 47.26 | 89.96 | 90.07 | 208 | 2.09 |
| scene | 95 | one threshold, plain | 0.01 | 0.12 | 100.00 | 100.00 | 11 | 0.11 |
| scene | 95 | per class, plain | 19.54 | 21.37 | 94.03 | 94.07 | 204 | 2.05 |
| scene | 95 | per class, guarded | 16.37 | 17.20 | 94.41 | 94.51 | 127 | 1.28 |
| scene | 99 | one threshold, plain | 0.01 | 0.00 | 100.00 | n/a | 1 | 0.01 |
| scene | 99 | per class, plain | 0.11 | 0.11 | 100.00 | 100.00 | 0 | 0.00 |

## What these numbers are and are not

- The test role took no part. The thresholds recorded next to this report are among those the one final evaluation planned on it applies, unchanged.
- The `dev` labels chose the encoder, the prompts and the scale, and the thresholds of the other triage record were chosen on them. They did not choose the thresholds here, so the check is one of these thresholds on images they were not fitted to, with a model that was tuned on those images. Both roles come from the same dataset.
- The scale was fitted to make the confidences better estimates of the probability of being right. Whether it also changes which labels are accepted is measured in the section above, for this run only.
- The guarded rule is a caution, not a guarantee: the bound is evaluated at every possible threshold and the largest passing set is taken, which a single interval does not account for, and the labels of the two roles share whatever is systematic in the dataset.
- An accuracy is counted against the dataset's own labels. Where those are wrong or debatable (`partly cloudy` against `clear`, say), an accepted label that disagrees counts as an error and one that agrees as right.
- Coverage is the share of labels accepted among images with a defined ground truth, per label type. It is not yet a statement about review work or cost: images without a defined truth would be labeled too, and cost depends on how long a review takes and on what an accepted wrong label costs later.
- This set was added after the thresholds chosen on `dev` had been applied to the training pool and that result had been read (`reports/triage.md`), and before any model output was scored against a label of the test role. What prompted it: `dev` holds about a seventh as many labels, so a rule chosen there, the guarded ones above all, has less to go on. Rules, targets and levels were not changed; which of the two sets does better on the test role was not known when both were fixed, and both are evaluated there.
- For this open-role rerun the threshold search excludes the training image duplicated in the official test split. The counts and curves still describe the complete roles. The historical test report used the original pool.
