# Confidence calibration of the zero-shot labels

Encoder `open_clip:ViT-L-14-quickgelu/openai@longest`, prompt set `v5`. A zero-shot label is the class whose prompts an image is most similar to; its confidence is the largest value of `softmax(scale * cosine similarity)` over the classes of that label type. This report asks whether that confidence can be read as a probability: of the labels given with confidence 0.9, are about nine in ten right?

One scale per label type is fitted by maximum likelihood (temperature scaling) on the `dev` role. Multiplying every score of an image by the same positive number cannot change which class scores highest, so within a role the labels and the accuracy are the same in every row of a table below; the script stops if they are not. Images whose ground truth is `undefined` are left out of fitting and scoring.

## Fitted scales

The search range was 1 to 1000. "Relative temperature" is the encoder's scale divided by the fitted one. It gives the direction of the rescaling: above 1 the fit flattens the probabilities and lowers every confidence, below 1 it sharpens them and raises every confidence.

| label type | dev images | encoder's scale | fitted scale | relative temperature | scales of the 5 folds |
| --- | --- | --- | --- | --- | --- |
| weather | 8,843 | 100 | 83.56 | 1.197 | 82.79 to 84.41 |
| timeofday | 9,965 | 100 | 107.45 | 0.931 | 106.92 to 107.89 |
| scene | 9,947 | 100 | 73.40 | 1.362 | 73.00 to 74.25 |

## Before and after

ECE is the expected calibration error with 15 equal-width confidence bins: per bin, the absolute difference between mean confidence and the share of correct labels, averaged with the bins weighted by their number of images. It is given in percentage points with a 95% percentile interval from 1,000 resamples of the scored images (scale held fixed). "Change" is the ECE of a row minus that of the encoder's own scale on the same images, with an interval from the same resamples. "Equal-mass ECE" uses bins with equally many images. NLL is the mean negative log-likelihood in nats, Brier the mean squared distance between the probabilities and the truth; lower is better for both.

- *encoder's own scale*: what the confidences are without any fitting.
- *fitted on these images*: the scale fitted on all images of the role and scored on the same images. It has the lowest NLL one scale can reach there; the fit does not minimise ECE or Brier, and the row is not an estimate for other images.
- *cross-fitted*: the role is cut into 5 folds with every class spread evenly; each fold is scored with a scale fitted on the other folds.
- *fitted on the other role*: the scale fitted on `dev` applied to the `probe_train` role. Encoder and prompts were ranked by their `dev` scores and the scale was fitted on `dev`; the `probe_train` labels were read by those earlier steps only to name the majority class of a baseline. (The linear probes were trained on them, but the probes play no part here.)

### weather

| role | images | scale | value | accuracy % | mean confidence % | ECE (95% interval) | change | equal-mass ECE | NLL | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 8,843 | encoder's own scale | 100.00 | 71.04 | 74.18 | 3.91 (3.26 to 4.87) | n/a | 3.98 | 0.8852 | 0.4275 |
| dev | 8,843 | fitted on these images | 83.56 | 71.04 | 68.79 | 3.25 (2.56 to 4.24) | -0.66 (-2.08 to +0.74) | 3.52 | 0.8715 | 0.4299 |
| dev | 8,843 | cross-fitted | 82.79 to 84.41 | 71.04 | 68.79 | 3.43 (2.68 to 4.35) | -0.48 (-1.93 to +0.86) | 3.55 | 0.8716 | 0.4300 |
| probe_train | 61,866 | encoder's own scale | 100.00 | 71.72 | 74.37 | 3.42 (3.17 to 3.77) | n/a | 3.46 | 0.8682 | 0.4220 |
| probe_train | 61,866 | fitted on the other role | 83.56 | 71.72 | 68.96 | 3.43 (3.13 to 3.80) | +0.02 (-0.49 to +0.52) | 3.58 | 0.8569 | 0.4244 |

### timeofday

| role | images | scale | value | accuracy % | mean confidence % | ECE (95% interval) | change | equal-mass ECE | NLL | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 9,965 | encoder's own scale | 100.00 | 91.51 | 90.25 | 1.57 (1.43 to 2.24) | n/a | 1.80 | 0.2502 | 0.1284 |
| dev | 9,965 | fitted on these images | 107.45 | 91.51 | 91.21 | 1.16 (0.89 to 1.73) | -0.41 (-0.85 to -0.18) | 1.34 | 0.2493 | 0.1281 |
| dev | 9,965 | cross-fitted | 106.92 to 107.89 | 91.51 | 91.21 | 1.15 (0.89 to 1.71) | -0.41 (-0.87 to -0.19) | 1.33 | 0.2493 | 0.1281 |
| probe_train | 69,861 | encoder's own scale | 100.00 | 92.04 | 90.41 | 1.70 (1.59 to 1.91) | n/a | 1.73 | 0.2388 | 0.1216 |
| probe_train | 69,861 | fitted on the other role | 107.45 | 92.04 | 91.37 | 0.91 (0.80 to 1.11) | -0.79 (-0.92 to -0.65) | 1.03 | 0.2373 | 0.1211 |

### scene

| role | images | scale | value | accuracy % | mean confidence % | ECE (95% interval) | change | equal-mass ECE | NLL | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 9,947 | encoder's own scale | 100.00 | 73.12 | 79.81 | 6.77 (6.13 to 7.73) | n/a | 6.69 | 0.8193 | 0.3980 |
| dev | 9,947 | fitted on these images | 73.40 | 73.12 | 71.92 | 2.81 (2.20 to 3.70) | -3.96 (-5.36 to -2.57) | 2.82 | 0.7785 | 0.3933 |
| dev | 9,947 | cross-fitted | 73.00 to 74.25 | 73.12 | 71.92 | 2.80 (2.23 to 3.74) | -3.97 (-5.32 to -2.58) | 2.93 | 0.7786 | 0.3933 |
| probe_train | 69,634 | encoder's own scale | 100.00 | 72.82 | 79.84 | 7.02 (6.73 to 7.33) | n/a | 7.02 | 0.8275 | 0.4012 |
| probe_train | 69,634 | fitted on the other role | 73.40 | 72.82 | 71.87 | 2.44 (2.16 to 2.76) | -4.58 (-5.14 to -4.06) | 2.42 | 0.7853 | 0.3960 |

![Share of correct labels against mean confidence per bin, dev role](figures/calibration.png)

Each point is one confidence bin of the `dev` role; on the diagonal, confidence and accuracy agree. Bins with fewer than 20 images are drawn as hollow markers and not joined to the line, because a handful of images can put such a point anywhere. The lower panels show how many images each bin holds, on a logarithmic axis.

## Reliability by confidence bin

The `dev` role, with the encoder's own scale and cross-fitted. Empty bins are left out. Confidence and share correct in percent.

### weather

| confidence bin | images (encoder's scale) | mean confidence | share correct | images (cross-fitted) | mean confidence | share correct |
| --- | --- | --- | --- | --- | --- | --- |
| 0.200 to 0.267 | 6 | 25.99 | 33.33 | 9 | 25.05 | 44.44 |
| 0.267 to 0.333 | 58 | 31.22 | 34.48 | 109 | 30.93 | 38.53 |
| 0.333 to 0.400 | 208 | 37.23 | 42.31 | 343 | 37.15 | 48.10 |
| 0.400 to 0.467 | 427 | 43.45 | 48.48 | 582 | 43.54 | 50.17 |
| 0.467 to 0.533 | 649 | 50.17 | 47.46 | 811 | 50.14 | 52.53 |
| 0.533 to 0.600 | 679 | 56.72 | 55.52 | 893 | 56.77 | 60.81 |
| 0.600 to 0.667 | 784 | 63.42 | 60.46 | 991 | 63.47 | 66.90 |
| 0.667 to 0.733 | 921 | 70.17 | 66.88 | 1,146 | 69.97 | 73.47 |
| 0.733 to 0.800 | 1,082 | 76.67 | 74.68 | 1,191 | 76.77 | 79.76 |
| 0.800 to 0.867 | 1,355 | 83.52 | 80.37 | 1,432 | 83.28 | 82.75 |
| 0.867 to 0.933 | 1,710 | 89.99 | 83.92 | 1,053 | 89.71 | 87.37 |
| 0.933 to 1.000 | 964 | 95.72 | 89.00 | 283 | 95.40 | 88.34 |

### timeofday

| confidence bin | images (encoder's scale) | mean confidence | share correct | images (cross-fitted) | mean confidence | share correct |
| --- | --- | --- | --- | --- | --- | --- |
| 0.333 to 0.400 | 1 | 38.95 | 100.00 | 1 | 39.40 | 100.00 |
| 0.400 to 0.467 | 8 | 43.52 | 37.50 | 7 | 43.68 | 28.57 |
| 0.467 to 0.533 | 171 | 51.13 | 48.54 | 144 | 51.14 | 47.92 |
| 0.533 to 0.600 | 266 | 57.05 | 55.26 | 231 | 56.62 | 52.38 |
| 0.600 to 0.667 | 338 | 63.31 | 63.61 | 332 | 63.21 | 65.06 |
| 0.667 to 0.733 | 351 | 70.23 | 72.65 | 327 | 70.25 | 70.03 |
| 0.733 to 0.800 | 457 | 76.81 | 76.37 | 407 | 76.79 | 74.45 |
| 0.800 to 0.867 | 668 | 83.62 | 83.08 | 605 | 83.64 | 80.83 |
| 0.867 to 0.933 | 1,506 | 90.62 | 93.56 | 1,259 | 90.63 | 91.66 |
| 0.933 to 1.000 | 6,199 | 97.04 | 98.44 | 6,652 | 97.45 | 98.24 |

### scene

| confidence bin | images (encoder's scale) | mean confidence | share correct | images (cross-fitted) | mean confidence | share correct |
| --- | --- | --- | --- | --- | --- | --- |
| 0.200 to 0.267 | 3 | 24.06 | 0.00 | 9 | 24.96 | 11.11 |
| 0.267 to 0.333 | 30 | 31.08 | 30.00 | 92 | 31.21 | 36.96 |
| 0.333 to 0.400 | 133 | 37.09 | 39.85 | 301 | 37.15 | 38.54 |
| 0.400 to 0.467 | 303 | 43.65 | 38.61 | 559 | 43.70 | 48.84 |
| 0.467 to 0.533 | 612 | 50.33 | 50.33 | 894 | 50.18 | 54.81 |
| 0.533 to 0.600 | 691 | 56.66 | 53.84 | 983 | 56.65 | 59.31 |
| 0.600 to 0.667 | 730 | 63.42 | 57.67 | 961 | 63.37 | 66.60 |
| 0.667 to 0.733 | 786 | 69.92 | 62.21 | 979 | 70.10 | 72.83 |
| 0.733 to 0.800 | 843 | 76.76 | 69.99 | 1,178 | 76.70 | 79.46 |
| 0.800 to 0.867 | 1,103 | 83.57 | 74.89 | 1,402 | 83.30 | 83.52 |
| 0.867 to 0.933 | 1,625 | 90.41 | 82.03 | 1,544 | 89.96 | 88.73 |
| 0.933 to 1.000 | 3,088 | 97.06 | 89.22 | 1,045 | 96.22 | 90.53 |

## By predicted class

One scale moves all confidences of a label type together. It cannot make the model less sure of one class and more sure of another: where one class is too confident and another not confident enough, the two need opposite adjustments and no single scale closes both gaps. The table groups the images of the `probe_train` role by the label they were given. "Gap" is mean confidence minus the share of those labels that are correct, in percentage points: positive means too sure.

### weather

| predicted class | images given this label | share correct % | mean confidence % (encoder's scale) | gap | mean confidence % (fitted scale) | gap |
| --- | --- | --- | --- | --- | --- | --- |
| clear | 45,587 | 76.08 | 77.08 | +1.01 | 71.38 | -4.70 |
| overcast | 5,490 | 59.45 | 61.16 | +1.70 | 56.06 | -3.39 |
| partly cloudy | 3,162 | 32.92 | 58.69 | +25.77 | 55.24 | +22.32 |
| rainy | 4,348 | 64.31 | 73.14 | +8.83 | 68.33 | +4.03 |
| snowy | 3,033 | 84.21 | 77.28 | -6.92 | 72.70 | -11.51 |
| foggy | 246 | 13.82 | 53.84 | +40.02 | 49.73 | +35.91 |

### timeofday

| predicted class | images given this label | share correct % | mean confidence % (encoder's scale) | gap | mean confidence % (fitted scale) | gap |
| --- | --- | --- | --- | --- | --- | --- |
| daytime | 35,456 | 94.89 | 90.10 | -4.79 | 91.06 | -3.83 |
| night | 27,955 | 98.40 | 94.87 | -3.53 | 95.71 | -2.69 |
| dawn/dusk | 6,450 | 48.81 | 72.79 | +23.98 | 74.24 | +25.43 |

### scene

| predicted class | images given this label | share correct % | mean confidence % (encoder's scale) | gap | mean confidence % (fitted scale) | gap |
| --- | --- | --- | --- | --- | --- | --- |
| city street | 41,454 | 83.30 | 80.69 | -2.62 | 71.97 | -11.33 |
| highway | 14,602 | 77.23 | 84.67 | +7.44 | 77.75 | +0.52 |
| residential | 10,790 | 41.26 | 72.00 | +30.74 | 65.22 | +23.96 |
| parking lot | 1,447 | 20.94 | 70.84 | +49.90 | 63.54 | +42.60 |
| tunnel | 1,030 | 11.84 | 75.66 | +63.82 | 69.58 | +57.73 |
| gas stations | 311 | 7.72 | 67.77 | +60.06 | 60.53 | +52.81 |

## What these numbers are and are not

- The test role took no part. One final evaluation of the models on its labels is planned, after every setting of the later steps is fixed; the scales in the first table are the ones used then.
- The prompts were tuned on the `dev` role, so its accuracy is a tuned number, and the scales were fitted there too. The `probe_train` rows show the fitted scale on images whose labels neither choice was scored on; they come from the same dataset and the same kind of camera and say nothing about data from elsewhere.
- ECE looks at the top label only and depends on the binning. It is an average of absolute gaps, so sampling noise alone can make it positive: a perfectly calibrated model need not score zero on a finite sample, and with fewer images noise alone can produce a larger value. Resampling adds noise of the same kind once more, which is why an interval can sit mostly above its own point value. The interval says how far the number moves with the choice of images. It is not a test of perfect calibration, and it does not cover the uncertainty of the fitted scale. The scales of the folds are a sensitivity check on that, not an interval: the fits behind them share most of their images.
- A small ECE over all images does not make every group calibrated. The tables by predicted class show the groups one scale leaves over- or under-confident.
- Images with `undefined` ground truth still get a label and a confidence when the labels are used; nothing here says how good those are.
- Calibration says how far a confidence can be trusted, not how good the labels are. Accuracy is unchanged by construction.
