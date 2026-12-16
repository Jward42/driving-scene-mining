# A model's review of disagreements between zero-shot labels and the dataset

Encoder `open_clip:ViT-L-14-quickgelu/openai@longest`, prompt set `v5`, role `test`. The other reports count a zero-shot label as wrong when it differs from a defined label of the dataset. That the dataset is right in such a case is an assumption of every accuracy in them. This review takes a sample of those disagreements and asks a second model, `gemini-4-neon-high`, which of the two labels describes the image. What it reports are that model's answers: not corrections of either side, and not a person's review. Below, "the reviewer" is that model. How far it agrees with a person on items both answered is a separate report (`error_analysis_agreement.md`), and these tables should be read with it.

## How the review was done

- **Sample.** Of every label type, 67 disagreements were drawn (all, where there were fewer), grouped by the dataset's class. Every group first gave 2 items (all it had, if it had fewer); the rest was shared in proportion to what was then left in each group. The draw is fixed by a seed.
- **Blind to the source.** The model was given the same captioned picture a person is shown, the two labels as `A` and `B` in an order drawn at random per item, the questions and the classes of the label type. It was not told which label was the reviewed model's, nor the confidence, and was not given the key or any other answer: every item was a call of its own, started in a directory that held that one picture. The program that reaches the model was not otherwise confined, so this is what the model was given, not what it was prevented from reading. An answer was accepted only if it gave back the item number printed in the caption of the picture, which the text of the question does not contain: a check that the caption was read.
- **Questions first.** The questions and the answers allowed were written and committed before the role was evaluated and before the sample was drawn (`configs/error_analysis.yaml`).
- **One reviewer, one pass.** All 201 items drawn were answered, and the key that says which label was whose was joined after that. Every item was asked once. The same question asked again may be answered differently; how often was not measured.
- The sample was drawn at commit `7bd017cb7ae29ff3d22b964c0f810642f6eddaa6` from the table of labels of the one evaluation of the role (SHA-256 `bcea96fc5a18…`); the sheet counted here has SHA-256 `5a94d2e2eb16…`.

The answers to *which of the two labels describes this image*:

- `A`: I can see enough to say that A describes the image and B does not.
- `B`: I can see enough to say that B describes the image and A does not.
- `both`: I can see evidence in the image that supports each of the two labels.
- `neither`: I can see enough to reject both labels. Naming the class that fits in `note` is welcome and not required.
- `unclear`: I cannot tell from this frame.

## The sample

| label type | labels with a defined truth | disagreements | disagreements % | drawn | answered |
| --- | --- | --- | --- | --- | --- |
| scene | 19,902 | 5,573 | 28.0 | 67 | 67 |
| timeofday | 19,958 | 1,604 | 8.0 | 67 | 67 |
| weather | 17,660 | 5,030 | 28.5 | 67 | 67 |

## Which label fits, in the reviewer's judgement

Items are counts in the sample. The interval is a 95% Wilson interval of the share of items as if they were a simple random sample, which they are not quite; it is not an interval for the last column, for which none is given. The last column lets every item stand for the disagreements of the group it was drawn from, which undoes the minimum per group: it is the estimate the design gives for the share among all disagreements of the label type, and it is given only where every item drawn was answered. None of these shares is a correction to an accuracy: labels on which model and dataset agree were not reviewed.

| label type | reviewer's answer | items | % of items | interval % | reviewer's judgement, % of dataset/model disagreements (weighted) | median confidence |
| --- | --- | --- | --- | --- | --- | --- |
| scene | only the dataset's label fits | 15 | 22.4 | 14.1 to 33.7 | 22.1 | 0.558 |
| scene | only the model's label fits | 22 | 32.8 | 22.8 to 44.7 | 32.4 | 0.722 |
| scene | both fit | 21 | 31.3 | 21.5 to 43.2 | 31.3 | 0.531 |
| scene | neither fits | 2 | 3.0 | 0.8 to 10.2 | 3.1 | 0.729 |
| scene | cannot tell from the frame | 7 | 10.4 | 5.2 to 20.0 | 11.1 | 0.584 |
| timeofday | only the dataset's label fits | 8 | 11.9 | 6.2 to 21.8 | 12.3 | 0.641 |
| timeofday | only the model's label fits | 24 | 35.8 | 25.4 to 47.8 | 35.7 | 0.944 |
| timeofday | both fit | 34 | 50.7 | 39.1 to 62.3 | 50.5 | 0.708 |
| timeofday | neither fits | 0 | 0.0 | 0.0 to 5.4 | 0.0 | n/a |
| timeofday | cannot tell from the frame | 1 | 1.5 | 0.3 to 8.0 | 1.5 | 0.601 |
| weather | only the dataset's label fits | 18 | 26.9 | 17.7 to 38.5 | 28.1 | 0.611 |
| weather | only the model's label fits | 25 | 37.3 | 26.7 to 49.3 | 36.9 | 0.677 |
| weather | both fit | 9 | 13.4 | 7.2 to 23.6 | 12.7 | 0.611 |
| weather | neither fits | 4 | 6.0 | 2.3 to 14.4 | 6.4 | 0.488 |
| weather | cannot tell from the frame | 11 | 16.4 | 9.4 to 27.1 | 15.8 | 0.666 |

The confidence is the model's, under the fitted scale. It was not shown to the reviewer.

## What in the image makes the choice hard

The main visible reason, one per answered item; none is asked for where the reviewer could not tell from the frame. These are statements about the images, not about why the model or an annotator chose a label.

- `boundary`: The scene itself shows features of both classes, for example thin or broken cloud, or a street that is part residential and part commercial.
- `cue`: The scene is one of the two, but something visible is typical of the other, for example a wet road without rain, lit street lamps in daylight, an underpass that looks like a tunnel, snow at the roadside under a clear sky.
- `quality`: What the picture shows of the scene is not enough to tell the two apart; mark what is wrong with it in `conditions`.
- `none`: The choice is easy and nothing visible is typical of the other label.
- `unsure`: Something makes the choice hard, but no single main reason stands out.
- `other`: A reason that is none of the above; say what in `note`.

| label type | reason | only the dataset's label fits | only the model's label fits | both fit | neither fits | cannot tell from the frame | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scene | `boundary` | 2 | 2 | 21 | 0 | 0 | 25 |
| scene | `cue` | 9 | 11 | 0 | 0 | 0 | 20 |
| scene | `quality` | 3 | 1 | 0 | 1 | 7 | 12 |
| scene | `none` | 1 | 8 | 0 | 0 | 0 | 9 |
| scene | `unsure` | 0 | 0 | 0 | 0 | 0 | 0 |
| scene | `other` | 0 | 0 | 0 | 1 | 0 | 1 |
| timeofday | `boundary` | 1 | 6 | 34 | 0 | 0 | 41 |
| timeofday | `cue` | 5 | 11 | 0 | 0 | 0 | 16 |
| timeofday | `quality` | 0 | 0 | 0 | 0 | 1 | 1 |
| timeofday | `none` | 2 | 7 | 0 | 0 | 0 | 9 |
| timeofday | `unsure` | 0 | 0 | 0 | 0 | 0 | 0 |
| timeofday | `other` | 0 | 0 | 0 | 0 | 0 | 0 |
| weather | `boundary` | 12 | 4 | 9 | 3 | 0 | 28 |
| weather | `cue` | 3 | 12 | 0 | 1 | 0 | 16 |
| weather | `quality` | 1 | 0 | 0 | 0 | 11 | 12 |
| weather | `none` | 2 | 8 | 0 | 0 | 0 | 10 |
| weather | `unsure` | 0 | 0 | 0 | 0 | 0 | 0 |
| weather | `other` | 0 | 1 | 0 | 0 | 0 | 1 |

## Visible conditions of the picture

Any number of conditions per item, whether or not they were the reason above, so the rows of a label type do not add up to its items.

- `glare`: Sun, headlights or reflections wash out part of the image, or there is lens flare.
- `dark`: Large parts are underexposed or noisy.
- `blur`: Motion blur or defocus.
- `windshield`: Drops, dirt, wipers, or a reflection of the dashboard on the windshield.
- `blocked`: A vehicle or a structure fills most of the view.
- `other`: Another visibility problem, such as haze or compression artefacts; say what in `note`.

| label type | condition | only the dataset's label fits | only the model's label fits | both fit | neither fits | cannot tell from the frame | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| scene | `glare` | 3 | 10 | 5 | 0 | 2 | 20 |
| scene | `dark` | 7 | 14 | 7 | 1 | 7 | 36 |
| scene | `blur` | 3 | 6 | 4 | 1 | 3 | 17 |
| scene | `windshield` | 8 | 14 | 11 | 0 | 1 | 34 |
| scene | `blocked` | 1 | 0 | 0 | 0 | 0 | 1 |
| scene | `other` | 0 | 0 | 0 | 0 | 0 | 0 |
| scene | none marked |  |  |  |  |  | 10 |
| timeofday | `glare` | 1 | 8 | 11 | 0 | 0 | 20 |
| timeofday | `dark` | 0 | 8 | 8 | 0 | 1 | 17 |
| timeofday | `blur` | 2 | 5 | 10 | 0 | 1 | 18 |
| timeofday | `windshield` | 5 | 15 | 13 | 0 | 1 | 34 |
| timeofday | `blocked` | 0 | 0 | 2 | 0 | 0 | 2 |
| timeofday | `other` | 1 | 0 | 1 | 0 | 0 | 2 |
| timeofday | none marked |  |  |  |  |  | 14 |
| weather | `glare` | 1 | 6 | 0 | 0 | 7 | 14 |
| weather | `dark` | 6 | 6 | 0 | 0 | 10 | 22 |
| weather | `blur` | 4 | 5 | 2 | 0 | 7 | 18 |
| weather | `windshield` | 9 | 15 | 7 | 4 | 7 | 42 |
| weather | `blocked` | 1 | 0 | 0 | 0 | 0 | 1 |
| weather | `other` | 1 | 0 | 0 | 0 | 2 | 3 |
| weather | none marked |  |  |  |  |  | 14 |

## The most frequent pairs in the sample

Up to 5 pairs of dataset label and model label per label type, by the number of items.

| label type | dataset | model | only the dataset's label fits | only the model's label fits | both fit | neither fits | cannot tell from the frame | all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scene | city street | residential | 3 | 0 | 6 | 0 | 7 | 16 |
| scene | highway | city street | 0 | 12 | 3 | 0 | 0 | 15 |
| scene | residential | city street | 1 | 2 | 9 | 0 | 0 | 12 |
| scene | city street | highway | 3 | 2 | 2 | 0 | 0 | 7 |
| scene | city street | parking lot | 2 | 2 | 0 | 0 | 0 | 4 |
| timeofday | daytime | dawn/dusk | 8 | 4 | 20 | 0 | 1 | 33 |
| timeofday | dawn/dusk | daytime | 0 | 14 | 9 | 0 | 0 | 23 |
| timeofday | night | dawn/dusk | 0 | 1 | 5 | 0 | 0 | 6 |
| timeofday | daytime | night | 0 | 4 | 0 | 0 | 0 | 4 |
| timeofday | night | daytime | 0 | 1 | 0 | 0 | 0 | 1 |
| weather | partly cloudy | clear | 10 | 1 | 2 | 0 | 1 | 14 |
| weather | overcast | clear | 2 | 3 | 1 | 3 | 2 | 11 |
| weather | snowy | clear | 0 | 9 | 0 | 1 | 0 | 10 |
| weather | overcast | partly cloudy | 2 | 4 | 3 | 0 | 0 | 9 |
| weather | clear | rainy | 1 | 0 | 0 | 0 | 4 | 5 |

## What this does and does not show

- It describes the labels on which model and dataset disagree. Labels on which they agree were not looked at, so the review cannot say how often both are wrong together, and it gives no corrected accuracy.
- An answer is one model's reading of one image. The reviewing model and the model under review are both trained on images with text; where they share a habit, their agreement against the dataset is not independent evidence. `both fit` means that this reviewer reported support for each label on that item.
- The reviewer saw both candidate labels. What the reviewer would have answered without them was not measured.
- With this many items per label type a share is uncertain by tens of points; counts for single reasons, conditions or pairs are smaller still and are listed as counts for that reason.
- 38 items carry a free-text note of the reviewer. Notes and images are not part of this report.
- The review was made after the evaluation of the role, and no prompt, scale, threshold or query was changed because of it.
