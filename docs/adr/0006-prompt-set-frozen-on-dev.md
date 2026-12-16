# 6. Prompt set `v5`, tuned and frozen on the dev role

Status: accepted

## Context

Zero-shot labeling compares an image embedding with the embeddings of sentences that
describe each class. The wording of those sentences is a tuned setting: it may only look
at `dev` labels ([ADR 3](0003-official-splits-as-fixed-roles-with-a-locked-test-set.md)),
and it has to be fixed before the test role is evaluated.

A prompt set is a file under `configs/prompts/`: a list of templates and, per class, one or
more phrases. Every phrase goes into every template; the embeddings of the resulting
sentences are averaged per class and scaled back to unit length. Sets are scored with the
chosen encoder ([ADR 5](0005-image-encoder-chosen-on-dev.md)) on its stored embeddings of
the 10,000 `dev` images, so trying a set costs seconds on a CPU once its sentences are
embedded.

## Decision

Use prompt set `v5` from here on. It has the highest mean macro F1 over weather, time of
day and scene on `dev`, which is the rule written into `configs/labeling.yaml` in the
commit that added `v1` to `v3`, before the commit that holds their scores.

Six sets were scored ([report](../../reports/prompt_tuning.md), one report per set under
`reports/prompts/`):

| Set | What it changes | Mean macro F1 on dev |
| --- | --- | --- |
| `v0` | baseline: one template, one short phrase per class | 53.72% |
| `v1` | five templates | 54.92% |
| `v2` | one phrase per class that names visible cues | 54.34% |
| `v3` | five templates, both phrases | 56.83% |
| `v4` | `v3` without the descriptive phrase of eight classes | 58.03% |
| `v5` | weather of `v3` without the descriptive phrase of `foggy`, time of day of `v3`, scene of `v4` | 58.62% |

`v5` is 4.89 points above the baseline (paired bootstrap, 95% interval 4.12 to 5.66). Per
label type the gain is 3.52 points on weather (1.92 to 5.05), 1.16 on time of day (0.51 to
1.83) and 10.00 on scene (8.43 to 11.61).

The margin that decided the freeze is much smaller: `v5` is 0.59 points above the
runner-up `v4` (0.04 to 1.12). That margin is +1.98 points on time of day, -0.21 on weather
(-1.69 to 1.21) and exactly zero on scene, whose prompts are the same in both. The whole
gain over `v4` comes from taking back the time-of-day prompts of `v3`; the weather
experiment that was new in `v5` did not improve on `v4`.

How the search was kept small and traceable:

- **Each new set was committed before the commit that holds its scores.** `v0` is the
  baseline the encoders had already been compared with. `v1` to `v3` and the freezing rule
  are in one commit that precedes the first tuning report; `v4` and `v5` each precede the
  commit with their scores. The commit order shows the order of publication. It cannot
  show when a scoring command was first run on a working copy, or how often.
- **Six sets and no more.** The cap was written down together with `v4`, that is after
  `v0` to `v3` had been scored. Every further set is another look at the same 10,000
  images.
- **One set for all three label types.** `v5` combines parts of earlier sets. Its
  time-of-day and scene prompts are those of `v3` and `v4`, so their scores were to be
  expected; only its weather part was a new experiment.
- **Sets that lost stay in the list** and in the report.

## What these numbers do not show

- **The 58.62% is optimistic.** It is the best of six on the images it was picked on, and
  `v4` and `v5` were written after reading the per-class results of earlier sets on those
  images. The intervals do not account for either. The held-out estimate for the frozen
  set is the one-time evaluation on the test role; evaluating once protects it from
  selection, it does not make a macro F1 over classes with a handful of images precise.
- **Absolute quality is still modest.** With `v5`, three weather classes with more than
  700 images each have a recall between 19% and 42% (`partly cloudy`, `overcast`,
  `snowy`), mostly lost to `clear`. The three rare scene classes are found (recall 88% to
  100% on 49, 27 and 7 images) but at a precision of 11% to 22%. Picking the most similar
  class takes no account of how rare a class is. Wording does change how often a rare
  class is predicted (parking lots: 749 predictions with `v2`, 196 with `v5`, with 41 and
  43 of the 49 found), but it has not brought precision above 22%; thresholds and class
  priors, the subject of calibration and triage, are the remedy still to be tried.
- **Scores of rare classes are noisy, and the intervals understate it.** `foggy` has 13
  dev images. Its F1 moved between 1.4% and 16.7% across the sets and weighs one sixth in
  the weather macro F1, so part of the differences between sets on weather is the fate of
  a handful of images. `gas stations` has 7 dev images and all 7 are found: every
  bootstrap resample that contains the class shows a recall of 100%, so resampling cannot
  express how uncertain that recall is.
- **The phrases interact.** A class is predicted when its sentences are the most similar
  ones, so changing the phrase of one class changes the scores of the others. In `v4`,
  `dawn/dusk` kept two phrases while `daytime` and `night` kept one, and it then took 691
  daytime images where `v3` took 455. The per-class rule used to build `v4` could not see
  that.

## A reproducibility defect found on the way

`v5` has the same scene prompts as `v4`, yet first scored 0.01 points apart from it. All
prompts of a set were encoded as one half-precision batch, and the vector of a sentence
then depended on the other sentences in the batch (up to 5e-4 per component, cosine
similarity above 0.999999). Prompts are now encoded one by one, a GPU test compares the
vectors bit for bit, and every number that depends on prompt embeddings was recomputed.
The mean macro F1 of every encoder configuration and of every prompt set moved by at most
0.03 points and no ranking changed. Single scores moved more: up to 0.09 points for a
per-attribute score (weather accuracy of one SigLIP2 configuration, 48.15% to 48.06%) and
up to 0.17 points for a per-class F1 (`snowy` with `v1`, 38.41% to 38.58%). The tables in
this repository are the recomputed ones, and since the fix `v4` and `v5` score identically
on scene. The size of the vector differences was measured once before the fix; those
files were overwritten and are not part of the repository. Stored prompt embeddings now
record how they were encoded, and files from before the fix are refused.

## Consequences

- `configs/labeling.yaml` names the frozen set and pins the encoder store the sets were
  scored on. The tuning script refuses to run when the frozen set is not the one the rule
  picks on that store, so the report and the freeze cannot drift apart.
- Changing the frozen set after the test role has been evaluated would turn that
  evaluation into a tuned number.
- The test role is evaluated once for this pipeline, after calibration, thresholds and retrieval queries
  have also been chosen on `dev` and frozen. Seeing test results for the frozen prompts
  earlier would let them influence those later choices.
- The model comparison was repeated once with the frozen set, as ADR 5 required; encoder
  and resize mode stand.
- `dvc metrics show` lists the scores of every set from `reports/prompt_tuning.json`.
