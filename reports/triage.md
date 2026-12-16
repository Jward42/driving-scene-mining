# Triage of the zero-shot labels by confidence

Encoder `open_clip:ViT-L-14-quickgelu/openai@longest`, prompt set `v5`. A label whose confidence reaches a threshold is accepted as it is; the others would go to a person. Two numbers describe a threshold: **coverage**, the share of labels accepted, and the **accuracy of the accepted labels**. Both are counted over the images with a defined ground truth. The confidence is the largest value of `softmax(scale * cosine similarity)` with the scale fitted in the calibration step (weather 83.56, timeofday 107.45, scene 73.40).

Thresholds were chosen on the `dev` role for target accuracies of 90%, 95%, 99% and then applied, unchanged, to the `probe_train` role. Four rules are compared:

- *one threshold* for all labels of a label type, or one *per class*: a label is then accepted if its confidence reaches the threshold of the class it names, and each class has to reach the target on its own labels.
- *plain*: the lowest threshold at which the accepted labels of `dev` are right at least as often as the target asks. *guarded*: the lowest threshold at which the lower end of a one-sided 95% Wilson interval of that accuracy reaches the target, so that a handful of right labels is not taken as proof of a high accuracy.

Images whose ground truth is `undefined` are left out: weather: 1,157 of `dev`, 8,134 of `probe_train`; timeofday: 35 of `dev`, 139 of `probe_train`; scene: 53 of `dev`, 366 of `probe_train`. In use they would be labeled and accepted or reviewed like any other image.

## Did the thresholds chosen on one role hold on the other?

One row per rule, over the 3 label types and 3 targets. "Above" and "below" mean that the whole 95% Wilson interval of the accuracy on `probe_train` lies at or above, or below, the target. These are counts of what happened in this run, over pairs that share images and label types; they are not an estimate of how often a rule would hold elsewhere.

| rule | label type and target pairs | accepting any label | accuracy on probe_train at or above target | interval above target | interval below target |
| --- | --- | --- | --- | --- | --- |
| one threshold, plain | 9 | 7 | 3 | 2 | 1 |
| one threshold, guarded | 9 | 3 | 3 | 3 | 0 |
| per class, plain | 9 | 9 | 5 | 3 | 3 |
| per class, guarded | 9 | 4 | 4 | 4 | 0 |

## Coverage and accuracy by rule

Coverage and accuracy in percent; the interval is a 95% Wilson interval of the accuracy among the accepted labels of `probe_train`. "reached, not shown" means the accuracy is at or above the target but the interval reaches below it; "missed, not shown" the reverse.

### weather

Accepting every label: accuracy 71.04% on `dev` (8,843 labels) and 71.72% on `probe_train` (61,866 labels).

| target % | rule | dev coverage | dev accuracy | probe_train coverage | probe_train accuracy (95% interval) | against target |
| --- | --- | --- | --- | --- | --- | --- |
| 90 | one threshold, plain | 6.95 | 90.08 | 6.82 | 90.47 (89.55 to 91.32) | reached, not shown |
| 90 | one threshold, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 90 | per class, plain | 5.39 | 90.15 | 6.12 | 89.23 (88.20 to 90.18) | missed, not shown |
| 90 | per class, guarded | 1.45 | 94.53 | 1.52 | 92.12 (90.22 to 93.68) | above |
| 95 | one threshold, plain | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 95 | one threshold, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 95 | per class, plain | 1.82 | 95.65 | 1.94 | 92.09 (90.43 to 93.49) | below |
| 95 | per class, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 99 | one threshold, plain | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 99 | one threshold, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 99 | per class, plain | 0.26 | 100.00 | 0.34 | 88.10 (83.02 to 91.81) | below |
| 99 | per class, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |

### timeofday

Accepting every label: accuracy 91.51% on `dev` (9,965 labels) and 92.04% on `probe_train` (69,861 labels).

| target % | rule | dev coverage | dev accuracy | probe_train coverage | probe_train accuracy (95% interval) | against target |
| --- | --- | --- | --- | --- | --- | --- |
| 90 | one threshold, plain | 100.00 | 91.51 | 99.99 | 92.04 (91.84 to 92.24) | above |
| 90 | one threshold, guarded | 100.00 | 91.51 | 99.99 | 92.04 (91.84 to 92.24) | above |
| 90 | per class, plain | 90.80 | 96.13 | 91.58 | 96.32 (96.17 to 96.46) | above |
| 90 | per class, guarded | 89.99 | 96.19 | 90.76 | 96.44 (96.29 to 96.58) | above |
| 95 | one threshold, plain | 89.61 | 95.01 | 89.97 | 95.52 (95.35 to 95.68) | above |
| 95 | one threshold, guarded | 88.38 | 95.39 | 88.73 | 95.85 (95.69 to 96.00) | above |
| 95 | per class, plain | 89.33 | 96.42 | 90.04 | 96.63 (96.49 to 96.77) | above |
| 95 | per class, guarded | 87.58 | 96.73 | 88.28 | 96.91 (96.77 to 97.05) | above |
| 99 | one threshold, plain | 1.08 | 99.07 | 1.21 | 98.94 (97.99 to 99.44) | missed, not shown |
| 99 | one threshold, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 99 | per class, plain | 39.02 | 99.02 | 39.74 | 99.05 (98.93 to 99.16) | reached, not shown |
| 99 | per class, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |

### scene

Accepting every label: accuracy 73.12% on `dev` (9,947 labels) and 72.82% on `probe_train` (69,634 labels).

| target % | rule | dev coverage | dev accuracy | probe_train coverage | probe_train accuracy (95% interval) | against target |
| --- | --- | --- | --- | --- | --- | --- |
| 90 | one threshold, plain | 18.80 | 90.00 | 18.35 | 89.94 (89.41 to 90.45) | missed, not shown |
| 90 | one threshold, guarded | 1.61 | 94.38 | 1.43 | 93.35 (91.63 to 94.74) | above |
| 90 | per class, plain | 47.13 | 90.04 | 46.92 | 90.24 (89.91 to 90.55) | reached, not shown |
| 90 | per class, guarded | 41.48 | 91.06 | 41.08 | 91.45 (91.12 to 91.76) | above |
| 95 | one threshold, plain | 0.20 | 95.00 | 0.10 | 92.65 (83.91 to 96.82) | missed, not shown |
| 95 | one threshold, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 95 | per class, plain | 13.16 | 95.11 | 12.72 | 95.46 (95.01 to 95.87) | above |
| 95 | per class, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 99 | one threshold, plain | 0.13 | 100.00 | 0.05 | 91.18 (77.04 to 96.95) | below |
| 99 | one threshold, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |
| 99 | per class, plain | 0.46 | 100.00 | 0.33 | 89.87 (85.26 to 93.15) | below |
| 99 | per class, guarded | 0.00 | n/a | 0.00 | n/a | nothing accepted |

![Accuracy of the accepted labels against coverage](figures/triage.png)

The lines sweep one threshold from strict (left) to accepting everything (right), once on `dev` and once on `probe_train`; they start where 50 labels are accepted, because the accuracy of fewer labels jumps with every one of them. The markers are the per-class guarded rule on `probe_train`, one per target. Dashed lines mark the targets.

## Per-class thresholds of the guarded rule

Threshold chosen on `dev` ("none": no label of this class is accepted), and what it accepts on `probe_train`: number of labels and their accuracy in percent.

### weather

| predicted class | probe_train labels | threshold for 90% | accepted | accuracy | threshold for 95% | accepted | accuracy | threshold for 99% | accepted | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clear | 45,587 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| overcast | 5,490 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| partly cloudy | 3,162 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| rainy | 4,348 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| snowy | 3,033 | 0.866 | 939 | 92.12 | none | 0 | n/a | none | 0 | n/a |
| foggy | 246 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |

### timeofday

| predicted class | probe_train labels | threshold for 90% | accepted | accuracy | threshold for 95% | accepted | accuracy | threshold for 99% | accepted | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| daytime | 35,456 | 0.414 | 35,452 | 94.89 | 0.633 | 33,718 | 95.68 | none | 0 | n/a |
| night | 27,955 | 0.394 | 27,954 | 98.40 | 0.394 | 27,954 | 98.40 | none | 0 | n/a |
| dawn/dusk | 6,450 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |

### scene

| predicted class | probe_train labels | threshold for 90% | accepted | accuracy | threshold for 95% | accepted | accuracy | threshold for 99% | accepted | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| city street | 41,454 | 0.726 | 22,266 | 91.37 | none | 0 | n/a | none | 0 | n/a |
| highway | 14,602 | 0.884 | 6,339 | 91.70 | none | 0 | n/a | none | 0 | n/a |
| residential | 10,790 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| parking lot | 1,447 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| tunnel | 1,030 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |
| gas stations | 311 | none | 0 | n/a | none | 0 | n/a | none | 0 | n/a |

## Does the fitted scale change what is accepted?

A scale cannot change which class a label names. With more than two classes it can change which of two labels is the more confident one, because the confidence depends on all the scores of an image and not only on the gap between the best two. So thresholds chosen with another scale need not accept the same labels. The table repeats every rule with the encoder's own scale (100): thresholds chosen on `dev`, applied to `probe_train`. "Decided differently" counts the `probe_train` labels accepted with one scale and not with the other. Rows in which neither scale accepts anything are left out.

| label type | target % | rule | coverage, fitted scale | coverage, encoder's scale | accuracy, fitted scale | accuracy, encoder's scale | labels decided differently | % of labels |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| weather | 90 | one threshold, plain | 6.82 | 7.39 | 90.47 | 90.47 | 585 | 0.95 |
| weather | 90 | per class, plain | 6.12 | 9.67 | 89.23 | 89.92 | 2,889 | 4.67 |
| weather | 90 | per class, guarded | 1.52 | 1.53 | 92.12 | 91.97 | 34 | 0.05 |
| weather | 95 | per class, plain | 1.94 | 1.85 | 92.09 | 92.03 | 85 | 0.14 |
| weather | 99 | per class, plain | 0.34 | 0.30 | 88.10 | 87.70 | 25 | 0.04 |
| timeofday | 90 | one threshold, plain | 99.99 | 99.99 | 92.04 | 92.04 | 0 | 0.00 |
| timeofday | 90 | one threshold, guarded | 99.99 | 99.99 | 92.04 | 92.04 | 0 | 0.00 |
| timeofday | 90 | per class, plain | 91.58 | 91.52 | 96.32 | 96.33 | 45 | 0.06 |
| timeofday | 90 | per class, guarded | 90.76 | 90.76 | 96.44 | 96.44 | 0 | 0.00 |
| timeofday | 95 | one threshold, plain | 89.97 | 89.95 | 95.52 | 95.54 | 73 | 0.10 |
| timeofday | 95 | one threshold, guarded | 88.73 | 88.76 | 95.85 | 95.85 | 70 | 0.10 |
| timeofday | 95 | per class, plain | 90.04 | 90.06 | 96.63 | 96.63 | 25 | 0.04 |
| timeofday | 95 | per class, guarded | 88.28 | 88.26 | 96.91 | 96.92 | 19 | 0.03 |
| timeofday | 99 | one threshold, plain | 1.21 | 1.20 | 98.94 | 98.92 | 14 | 0.02 |
| timeofday | 99 | per class, plain | 39.74 | 39.72 | 99.05 | 99.05 | 68 | 0.10 |
| scene | 90 | one threshold, plain | 18.35 | 22.22 | 89.94 | 90.25 | 2,761 | 3.97 |
| scene | 90 | one threshold, guarded | 1.43 | 10.40 | 93.35 | 90.79 | 6,251 | 8.98 |
| scene | 90 | per class, plain | 46.92 | 47.67 | 90.24 | 90.33 | 1,732 | 2.49 |
| scene | 90 | per class, guarded | 41.08 | 41.80 | 91.45 | 91.52 | 1,356 | 1.95 |
| scene | 95 | one threshold, plain | 0.10 | 1.49 | 92.65 | 93.55 | 970 | 1.39 |
| scene | 95 | per class, plain | 12.72 | 15.51 | 95.46 | 95.32 | 1,999 | 2.87 |
| scene | 95 | per class, guarded | 0.00 | 7.10 | n/a | 96.64 | 4,942 | 7.10 |
| scene | 99 | one threshold, plain | 0.05 | 0.09 | 91.18 | 92.42 | 32 | 0.05 |
| scene | 99 | per class, plain | 0.33 | 0.30 | 89.87 | 89.95 | 38 | 0.05 |

## What these numbers are and are not

- The test role took no part. The thresholds recorded next to this report are among those the one final evaluation planned on it applies, unchanged.
- The `probe_train` labels were not used to choose encoder, prompts, scale or thresholds, but both roles come from the same dataset. A threshold that holds on `probe_train` has held on more images of the same kind, not on other cameras, places or seasons.
- The scale was fitted to make the confidences better estimates of the probability of being right. Whether it also changes which labels are accepted is measured in the section above, for this run only.
- The guarded rule is a caution, not a guarantee: the bound is evaluated at every possible threshold and the largest passing set is taken, which a single interval does not account for, and the labels of the two roles share whatever is systematic in the dataset.
- An accuracy is counted against the dataset's own labels. Where those are wrong or debatable (`partly cloudy` against `clear`, say), an accepted label that disagrees counts as an error and one that agrees as right.
- Coverage is the share of labels accepted among images with a defined ground truth, per label type. It is not yet a statement about review work or cost: images without a defined truth would be labeled too, and cost depends on how long a review takes and on what an accepted wrong label costs later.
