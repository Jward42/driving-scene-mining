# 5. Image encoder: OpenAI CLIP ViT-L/14, chosen on the dev role

Status: accepted; confirmed with the frozen prompts (see "Second comparison, with the frozen prompts")

## Context

Every later step reads the embeddings of one image encoder, so the encoder is chosen once.
It is a tuned decision and may only look at `dev` labels
([ADR 3](0003-official-splits-as-fixed-roles-with-a-locked-test-set.md)).

Three pretrained models available through open_clip were compared, each with the three
ways of turning the 1280x720 frame into the square the model expects:

| Candidate | Embedding size | Input | Parameters (image tower) |
| --- | --- | --- | --- |
| `ViT-B-16-SigLIP2-256` / `webli` | 768 | 256 px | 92.9 M |
| `ViT-L-14-quickgelu` / `openai` | 768 | 224 px | 304.0 M |
| `ViT-SO400M-14-SigLIP2` / `webli` | 1,152 | 224 px | 427.7 M |

The criterion is macro F1 of zero-shot labeling, averaged over weather, time of day and
scene, on the 10,000 `dev` images, with one baseline prompt per class
(`configs/prompts/v0.yaml`), the same for every model. Macro F1 rather than accuracy,
because the rare classes are the ones the project is about and accuracy is dominated by
the largest class. The ranking rule is applied by the comparison code, not by hand. The
repository holds no record that fixes the rule before the first results were seen (the
code and the first report were committed together), so the comparison should not be read
as preregistered.

## Decision

Use `ViT-L-14-quickgelu` with the `openai` weights.

Measured on `dev` ([full table](../../reports/model_selection.md)):

- Its three resize modes take the first three places: 53.72%, 53.08% and 52.49% mean macro
  F1. The best SigLIP2 result is 50.90% (`ViT-SO400M-14`, `longest`).
- A paired bootstrap of the difference to the first-placed configuration (1,000 resamples
  of the same images for both sides) puts every SigLIP2 configuration behind by an interval
  that excludes zero; the smallest gap is 2.82 points (95% interval 1.96 to 3.65).
- It is also not the most expensive candidate: in the run behind the report the same
  extraction ran at 167 to 168 images per second against 150 to 157 for `ViT-SO400M-14`
  (end to end, one run each, half precision; 183 to 191 against 173 to 176 in the run
  before it), and its vectors are two thirds the size.

The provisional resize mode is `longest` (scale the long side to 224 px and pad), the
first-placed configuration.

## What this comparison does not show

- **It is conditional on one prompt wording.** With the baseline prompts, five of the six
  SigLIP2 configurations label weather less accurately than always answering `clear`
  would (47.60% to 53.50% against a 60.45% majority baseline; the sixth reaches 61.10%),
  while all six are ahead of the chosen model on scene macro F1 (38.66% to 42.38% against
  35.40% to 37.66%). That pattern points at the prompts as much as at the models. A different wording could move every number, by a different amount for each
  model.
- **The resize modes of the chosen model are not clearly separated.** `longest` leads
  `squash` by 0.64 points with an interval of -0.03 to 1.37, which includes zero. It leads
  `shortest` by 1.23 points with an interval of 0.30 to 2.31, which excludes zero but only
  just, without correction for eight simultaneous comparisons. `squash` and `shortest`
  were not compared with each other. The ranking also flips
  between metrics: by mean accuracy `shortest` is the best of the three (76.76%) and
  `longest` the worst (75.67%).
- **The baseline is weak in absolute terms.** Scene accuracy of every candidate (66% to 70%)
  is only a few points above its 61.45% majority baseline. This table ranks candidates; it
  is not the labeling result of the project.
- **The intervals are exploratory.** The reference configuration was picked as the best of
  nine on the same images the intervals are computed from, which they do not account for.
  They support "the SigLIP2 candidates are behind with these prompts", not a significance
  claim. The unbiased measurement of the frozen choice is the held-out test evaluation.
- The throughput column is one run per configuration, end to end, and has not been broken
  down into image decoding and model time. It is not a benchmark. In the run behind the
  report the progress output shows the first 5,000-image shard finishing after 40 to 51
  seconds and the second 4 to 15 seconds later, so on a run this short the rate is
  dominated by a start-up cost of roughly 36 seconds that is the same for all three
  models. In the run before it that cost was roughly 29 seconds and every rate was 9 to
  22 percent higher; what the start-up time is spent on has not been measured.

## What stayed open, and the rule for closing it

When this decision was first written, prompt tuning had not started. The rule recorded
then: when the prompt set is frozen, all nine dev stores are scored once more with it, and
that table is published whatever it shows.

- The resize mode is then fixed to the best-ranked mode of the chosen model.
- The model is changed only if another candidate is ahead of it by a paired interval that
  excludes zero. Otherwise this decision stands. This is a decision rule on `dev`, written
  down in advance so that it is not chosen after seeing the table; it is not a test of
  significance, for the reason given above.

## Second comparison, with the frozen prompts

Prompt set `v5` was frozen ([ADR 6](0006-prompt-set-frozen-on-dev.md)) and the nine dev
stores were scored with it ([table](../../reports/model_selection_frozen.md)). The commit
that freezes the set and adds this comparison precedes the commit with its result, and no
choice was made between that commit and the table.

- `ViT-L-14-quickgelu` with `longest` is first again: 58.62% mean macro F1, then `squash`
  with 57.38% and `shortest` with 56.19%. The best SigLIP2 configuration reaches 53.28%
  (`ViT-SO400M-14`, `squash`).
- No candidate is ahead of the chosen one, so by the rule above the model stands and the
  resize mode is fixed to `longest`.
- The paired intervals of the first row against the others all exclude zero now (`squash`
  1.24 points, 0.47 to 2.08; the smallest SigLIP2 gap 5.34 points, 4.54 to 6.18). **This
  is not independent confirmation.** The six prompt versions were scored on the
  first-placed store only, and the frozen one was picked for its score there, which may
  favour that store. Against the baseline prompts the first row gained about 4.9 points,
  its `squash` and `shortest` stores about 4.3 and 3.7, and the six SigLIP2
  configurations between 0.7 and 3.1. How much the other candidates would gain from
  prompts tuned on their own stores was not measured, so the wider gap cannot be split
  into what the encoder contributes and what the tuning contributes. What the table does
  show is that nothing overtakes the chosen configuration when the prompts change, which
  is all the rule asks.
- By mean accuracy `longest` is now also the best mode of the chosen model (78.56% against
  76.85% and 76.77%), where with the baseline prompts it was the worst of the three.

Only after this are the `probe_train` and `test` images embedded. The test labels are
unlocked once, and not before the remaining tuned choices are fixed
([ADR 6](0006-prompt-set-frozen-on-dev.md)). A second read, for fine-tuned models, came
later and is recorded in [ADR 7](0007-final-evaluation-as-a-rehearsed-manual-command.md).

## A discarded first run

The first run of this comparison loaded the same OpenAI weights into the `ViT-L-14`
config, which uses a different activation function than the weights were trained with
([ADR 4](0004-embedding-store-format-and-identity.md)). Its results were discarded. For the
record, since it shows how little a summary number reveals: with the `shortest` mode the
mismatched model scored 52.43% mean macro F1 and the correct one 52.48% (both as scored
at the time; the correct build scores 52.49% since prompts are encoded one by one), while the
per-attribute scores moved by several points in both directions (weather 45.60% to 40.54%,
time of day 78.96% to 81.50%, scene 32.74% to 35.40%). On 500 `dev` images the embeddings
of the two builds have a median cosine similarity of 0.955 (minimum 0.877, full precision,
one run), where half against full precision of the correct build gives a median of 0.999997
(minimum 0.999967, [report](../../reports/precision_check.md)).
