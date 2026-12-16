# LoRA fine-tuning on the test role: real images against real plus synthetic

20,000 images of the `test` role, all real. Encoder `open_clip:ViT-L-14-quickgelu/openai@longest` with low-rank adapters on its image tower; the classifier is the class vectors of prompt set `v5`, whose text tower was not trained. Settings: `configs/lora.l1.yaml`, fixed before the first run.

Two arms, 3 seeds each (seeds 0, 1, 2). Both arms draw every class equally often and train for the same number of steps; in the arm `real+synth` part of the draws of a class go to synthetic frames of that class.

The test labels were read once for this report, for all models together, after the same script had been run on the dev role. No setting was changed afterwards.

## Macro F1

LoRA rows: mean over the seeds (lowest to highest seed). The baseline rows are the values of `reports/final_test.md`, scored by the same code on the same images.

| macro F1 | weather | timeofday | scene |
| --- | --- | --- | --- |
| zero-shot, frozen pipeline | 47.84% | 82.18% | 44.94% |
| linear probe on all labels of the training pool | 63.39% | 83.23% | 69.82% |
| LoRA, real | 70.30% (70.13% to 70.56%) | 85.09% (84.93% to 85.17%) | 68.99% (67.30% to 70.55%) |
| LoRA, real+synth | 70.57% (70.26% to 71.02%) | 85.17% (85.10% to 85.21%) | 69.76% (69.18% to 70.44%) |
| real+synth minus real | +0.27 pp (per seed: -0.13 pp, +0.13 pp, +0.80 pp) | +0.08 pp (per seed: +0.16 pp, +0.03 pp, +0.05 pp) | +0.77 pp (per seed: -0.11 pp, +0.06 pp, +2.38 pp) |

### weather: F1 per class

| class | true images | LoRA, real | LoRA, real+synth |
| --- | --- | --- | --- |
| clear | 10,756 | 92.67% (92.61% to 92.74%) | 92.78% (92.75% to 92.81%) |
| overcast | 2,568 | 78.38% (78.21% to 78.53%) | 78.42% (78.35% to 78.55%) |
| partly cloudy | 1,441 | 67.71% (67.25% to 68.12%) | 67.72% (67.46% to 68.23%) |
| rainy | 1,306 | 74.82% (74.61% to 75.12%) | 74.87% (74.57% to 75.13%) |
| snowy | 1,551 | 83.53% (83.39% to 83.66%) | 83.58% (83.47% to 83.65%) |
| foggy | 38 | 24.70% (23.08% to 27.03%) | 26.04% (24.14% to 28.07%) |

### timeofday: F1 per class

| class | true images | LoRA, real | LoRA, real+synth |
| --- | --- | --- | --- |
| daytime | 10,446 | 94.97% (94.95% to 94.99%) | 95.00% (94.99% to 95.03%) |
| night | 8,036 | 98.73% (98.70% to 98.75%) | 98.73% (98.69% to 98.75%) |
| dawn/dusk | 1,476 | 61.57% (61.05% to 61.84%) | 61.77% (61.50% to 61.91%) |

### scene: F1 per class

| class | true images | LoRA, real | LoRA, real+synth |
| --- | --- | --- | --- |
| city street | 12,288 | 84.37% (84.34% to 84.40%) | 84.29% (84.21% to 84.36%) |
| highway | 5,069 | 75.07% (74.83% to 75.21%) | 75.02% (74.86% to 75.14%) |
| residential | 2,382 | 64.84% (64.78% to 64.97%) | 64.77% (64.37% to 65.35%) |
| parking lot | 108 | 59.86% (59.52% to 60.38%) | 62.08% (60.63% to 63.07%) |
| tunnel | 49 | 78.11% (77.06% to 79.59%) | 81.53% (81.25% to 81.72%) |
| gas stations | 6 | 51.67% (42.86% to 58.82%) | 50.87% (47.06% to 55.56%) |

## What each model was trained on

| model | real images | synthetic frames | draws | synthetic draws | steps |
| --- | --- | --- | --- | --- | --- |
| real-seed0 | 62,998 | 0 | 128,000 | 0 (0.00%) | 2,000 |
| real-seed1 | 62,998 | 0 | 128,000 | 0 (0.00%) | 2,000 |
| real-seed2 | 62,998 | 0 | 128,000 | 0 (0.00%) | 2,000 |
| real-synth-seed0 | 62,998 | 924 | 128,000 | 2,520 (1.97%) | 2,000 |
| real-synth-seed1 | 62,998 | 924 | 128,000 | 2,438 (1.90%) | 2,000 |
| real-synth-seed2 | 62,998 | 924 | 128,000 | 2,483 (1.94%) | 2,000 |

## Reading these numbers

- 3 seeds per arm are few. A difference between the arms that is smaller than the spread between the seeds of one arm is not evidence of an effect.
- A rare class has few true images here (column *true images*), so its F1 moves in large steps and pulls the macro F1 with it.
- The linear probe keeps the embeddings and fits a new classifier on all labels of the training pool. LoRA changes the embeddings and keeps the zero-shot classifier. They answer different questions and are listed for scale only.
- One dataset. Nothing here says how the models behave on other cameras or regions.
