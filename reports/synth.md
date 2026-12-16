# Synthetic frames: what was generated and what was kept

Recipe file: `configs/synth.s1.yaml`. Checking model: `Qwen/Qwen2.5-VL-7B-Instruct`.

**1,700 frames generated, 924 kept (54.4%).** One run; no frame was generated twice and none was dropped before the check.

A frame is kept when the checking model, shown the frame and a fixed list of classes but not the intended labels, answers with every label the frame carries. A reply that could not be read counts as a failed check (0 of them).

## Per recipe

| recipe | generated | kept | retention |
| --- | --- | --- | --- |
| foggy-daytime | 300 | 230 | 76.7% |
| foggy-night | 300 | 181 | 60.3% |
| foggy-dusk | 200 | 94 | 47.0% |
| rainy-dusk | 200 | 91 | 45.5% |
| snowy-dusk | 100 | 22 | 22.0% |
| parking-lot | 300 | 80 | 26.7% |
| gas-station | 150 | 84 | 56.0% |
| tunnel | 150 | 142 | 94.7% |

## Per label type

How often the model's answer equals a label the frames carry. A frame is kept only if this holds for all of its labels, so the shares below are each at least as high as the retention of the frames concerned.

| label type | frames that carry it | confirmed by the model | share |
| --- | --- | --- | --- |
| weather | 1,550 | 1,239 | 79.9% |
| timeofday | 1,550 | 1,155 | 74.5% |
| scene | 600 | 393 | 65.5% |

## What these numbers are not

- Retention is agreement between two models. It is not a measured accuracy of the labels: the checking model was not scored against human labels here.
- A kept frame is one whose labels another model reads the same way. Whether the kept frames help a classifier is measured separately, on real images only.
