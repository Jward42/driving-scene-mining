# A person's review of disagreements between zero-shot labels and the dataset

Encoder `open_clip:ViT-L-14-quickgelu/openai@longest`, prompt set `v5`, role `test`. The other reports count a zero-shot label as wrong when it differs from a defined label of the dataset. That the dataset is right in such a case is an assumption of every accuracy in them. This review takes a sample of those disagreements and asks one person which of the two labels describes the image. What it reports are that person's judgements, not corrections of either side.

## How the review was done

- **Sample.** Of every label type, 67 disagreements were drawn (all, where there were fewer), grouped by the dataset's class. Every group first gave 2 items (all it had, if it had fewer); the rest was shared in proportion to what was then left in each group. The draw is fixed by a seed.
- **Blind to the source.** The reviewer saw the image and the two labels as `A` and `B`, in an order drawn at random per item, and was not shown which was the model's, nor the confidence. A reviewer who knows which confusions are common may still guess the source from the pair of labels itself; how often that happened is not known.
- **Questions first.** The questions and the answers allowed were written and committed before the role was evaluated and before the sample was drawn (`configs/error_analysis.yaml`).
- **One reviewer, one pass, not complete.** 83 of the 201 items drawn are answered in the sheet counted here. The key was joined with the sheet in this state; which items are still open may depend on the images. Nobody reviewed the items a second time, so nothing here says how far two people would agree.
- The sample was drawn at commit `7bd017cb7ae29ff3d22b964c0f810642f6eddaa6` from the table of labels of the one evaluation of the role (SHA-256 `bcea96fc5a18…`); the sheet counted here has SHA-256 `73223c0bbcf9…`.

The answers to *which of the two labels describes this image*:

- `A`: I can see enough to say that A describes the image and B does not.
- `B`: I can see enough to say that B describes the image and A does not.
- `both`: I can see evidence in the image that supports each of the two labels.
- `neither`: I can see enough to reject both labels. Naming the class that fits in `note` is welcome and not required.
- `unclear`: I cannot tell from this frame.

## The sample

| label type | labels with a defined truth | disagreements | disagreements % | drawn | answered |
| --- | --- | --- | --- | --- | --- |
| scene | 19,902 | 5,573 | 28.0 | 67 | 8 |
| timeofday | 19,958 | 1,604 | 8.0 | 67 | 8 |
| weather | 17,660 | 5,030 | 28.5 | 67 | 67 |

## Which label fits, in the reviewer's judgement

Items are counts in the sample. The interval is a 95% Wilson interval of the share of items as if they were a simple random sample, which they are not quite; it is not an interval for the last column, for which none is given. The last column lets every item stand for the disagreements of the group it was drawn from, which undoes the minimum per group: it is the estimate the design gives for the share among all disagreements of the label type, and it is given only where every item drawn was answered. None of these shares is a correction to an accuracy: labels on which model and dataset agree were not reviewed.

| label type | reviewer's answer | items | % of items | interval % | reviewer's judgement, % of dataset/model disagreements (weighted) | median confidence |
| --- | --- | --- | --- | --- | --- | --- |
| scene | only the dataset's label fits | 3 | 37.5 | 13.7 to 69.4 | n/a | 0.758 |
| scene | only the model's label fits | 4 | 50.0 | 21.5 to 78.5 | n/a | 0.681 |
| scene | both fit | 1 | 12.5 | 2.2 to 47.1 | n/a | 0.857 |
| scene | neither fits | 0 | 0.0 | 0.0 to 32.4 | n/a | n/a |
| scene | cannot tell from the frame | 0 | 0.0 | 0.0 to 32.4 | n/a | n/a |
| timeofday | only the dataset's label fits | 2 | 25.0 | 7.1 to 59.1 | n/a | 0.690 |
| timeofday | only the model's label fits | 4 | 50.0 | 21.5 to 78.5 | n/a | 0.941 |
| timeofday | both fit | 0 | 0.0 | 0.0 to 32.4 | n/a | n/a |
| timeofday | neither fits | 0 | 0.0 | 0.0 to 32.4 | n/a | n/a |
| timeofday | cannot tell from the frame | 2 | 25.0 | 7.1 to 59.1 | n/a | 0.708 |
| weather | only the dataset's label fits | 28 | 41.8 | 30.7 to 53.7 | 42.8 | 0.586 |
| weather | only the model's label fits | 19 | 28.4 | 19.0 to 40.1 | 27.3 | 0.699 |
| weather | both fit | 2 | 3.0 | 0.8 to 10.2 | 3.1 | 0.650 |
| weather | neither fits | 10 | 14.9 | 8.3 to 25.3 | 15.3 | 0.632 |
| weather | cannot tell from the frame | 8 | 11.9 | 6.2 to 21.8 | 11.4 | 0.611 |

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
| scene | `boundary` | 1 | 0 | 1 | 0 | 0 | 2 |
| scene | `cue` | 0 | 0 | 0 | 0 | 0 | 0 |
| scene | `quality` | 0 | 1 | 0 | 0 | 0 | 1 |
| scene | `none` | 2 | 3 | 0 | 0 | 0 | 5 |
| scene | `unsure` | 0 | 0 | 0 | 0 | 0 | 0 |
| scene | `other` | 0 | 0 | 0 | 0 | 0 | 0 |
| timeofday | `boundary` | 1 | 2 | 0 | 0 | 0 | 3 |
| timeofday | `cue` | 0 | 0 | 0 | 0 | 0 | 0 |
| timeofday | `quality` | 1 | 0 | 0 | 0 | 1 | 2 |
| timeofday | `none` | 0 | 2 | 0 | 0 | 0 | 2 |
| timeofday | `unsure` | 0 | 0 | 0 | 0 | 0 | 0 |
| timeofday | `other` | 0 | 0 | 0 | 0 | 1 | 1 |
| weather | `boundary` | 5 | 7 | 1 | 0 | 0 | 13 |
| weather | `cue` | 2 | 0 | 1 | 0 | 0 | 3 |
| weather | `quality` | 3 | 3 | 0 | 3 | 7 | 16 |
| weather | `none` | 18 | 8 | 0 | 6 | 1 | 33 |
| weather | `unsure` | 0 | 0 | 0 | 0 | 0 | 0 |
| weather | `other` | 0 | 1 | 0 | 1 | 0 | 2 |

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
| scene | `glare` | 0 | 0 | 0 | 0 | 0 | 0 |
| scene | `dark` | 2 | 3 | 0 | 0 | 0 | 5 |
| scene | `blur` | 0 | 0 | 0 | 0 | 0 | 0 |
| scene | `windshield` | 0 | 0 | 0 | 0 | 0 | 0 |
| scene | `blocked` | 0 | 0 | 0 | 0 | 0 | 0 |
| scene | `other` | 0 | 0 | 0 | 0 | 0 | 0 |
| scene | none marked |  |  |  |  |  | 3 |
| timeofday | `glare` | 0 | 0 | 0 | 0 | 0 | 0 |
| timeofday | `dark` | 0 | 0 | 0 | 0 | 0 | 0 |
| timeofday | `blur` | 0 | 0 | 0 | 0 | 0 | 0 |
| timeofday | `windshield` | 0 | 0 | 0 | 0 | 0 | 0 |
| timeofday | `blocked` | 0 | 0 | 0 | 0 | 0 | 0 |
| timeofday | `other` | 1 | 0 | 0 | 0 | 1 | 2 |
| timeofday | none marked |  |  |  |  |  | 6 |
| weather | `glare` | 0 | 1 | 0 | 0 | 0 | 1 |
| weather | `dark` | 0 | 3 | 0 | 2 | 7 | 12 |
| weather | `blur` | 0 | 0 | 0 | 1 | 0 | 1 |
| weather | `windshield` | 0 | 0 | 0 | 0 | 0 | 0 |
| weather | `blocked` | 0 | 0 | 0 | 0 | 0 | 0 |
| weather | `other` | 6 | 2 | 0 | 4 | 1 | 13 |
| weather | none marked |  |  |  |  |  | 40 |

## The most frequent pairs in the sample

Up to 5 pairs of dataset label and model label per label type, by the number of items.

| label type | dataset | model | only the dataset's label fits | only the model's label fits | both fit | neither fits | cannot tell from the frame | all |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scene | city street | residential | 2 | 1 | 1 | 0 | 0 | 4 |
| scene | highway | city street | 0 | 1 | 0 | 0 | 0 | 1 |
| scene | parking lot | highway | 1 | 0 | 0 | 0 | 0 | 1 |
| scene | parking lot | residential | 0 | 1 | 0 | 0 | 0 | 1 |
| scene | residential | city street | 0 | 1 | 0 | 0 | 0 | 1 |
| timeofday | dawn/dusk | daytime | 1 | 3 | 0 | 0 | 0 | 4 |
| timeofday | daytime | dawn/dusk | 0 | 1 | 0 | 0 | 2 | 3 |
| timeofday | night | dawn/dusk | 1 | 0 | 0 | 0 | 0 | 1 |
| weather | partly cloudy | clear | 11 | 0 | 1 | 2 | 0 | 14 |
| weather | overcast | clear | 4 | 2 | 0 | 4 | 1 | 11 |
| weather | snowy | clear | 2 | 5 | 1 | 1 | 1 | 10 |
| weather | overcast | partly cloudy | 6 | 3 | 0 | 0 | 0 | 9 |
| weather | clear | rainy | 1 | 1 | 0 | 1 | 2 | 5 |

## What this does and does not show

- It describes the labels on which model and dataset disagree. Labels on which they agree were not looked at, so the review cannot say how often both are wrong together, and it gives no corrected accuracy.
- An answer is one person's reading of one image at screen size. `both fit` means that this reviewer saw support for each label on that item.
- The reviewer saw both candidate labels. What the reviewer would have answered without them was not measured.
- With this many items per label type a share is uncertain by tens of points; counts for single reasons, conditions or pairs are smaller still and are listed as counts for that reason.
- 27 items carry a free-text note of the reviewer. Notes and images are not part of this report.
- The review was made after the evaluation of the role, and no prompt, scale, threshold or query was changed because of it.
- 27 cells in 26 rows of the sheet were outside the vocabulary as the reviewer wrote them (a word the sheet does not have, a typing slip, a reason without the detail it needs) and were brought into it before counting. The list is kept with the sheet; no change touches an answer that named one of the two labels.
