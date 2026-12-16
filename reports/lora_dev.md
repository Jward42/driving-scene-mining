# LoRA fine-tuning on the dev role: real images against real plus synthetic

10,000 images of the `dev` role, all real. Encoder `open_clip:ViT-L-14-quickgelu/openai@longest` with low-rank adapters on its image tower; the classifier is the class vectors of prompt set `v5`, whose text tower was not trained. Settings: `configs/lora.l1.yaml`, fixed before the first run.

Two arms, 3 seeds each (seeds 0, 1, 2). Both arms draw every class equally often and train for the same number of steps; in the arm `real+synth` part of the draws of a class go to synthetic frames of that class.

This run exists to check the script before it is used on the test role. No setting was chosen from it. With the untouched encoder the script gives macro F1 weather 46.07%, timeofday 82.12%, scene 47.66%; the committed evaluation of the frozen pipeline gives the same values to within 0.1 pp.

## Macro F1

LoRA rows: mean over the seeds (lowest to highest seed). The baseline rows are the values of `reports/final_dev.md`, scored by the same code on the same images.

| macro F1 | weather | timeofday | scene |
| --- | --- | --- | --- |
| zero-shot, frozen pipeline | 46.07% | 82.12% | 47.66% |
| linear probe on all labels of the training pool | 61.95% | 83.25% | 71.15% |
| LoRA, real | 69.06% (68.79% to 69.57%) | 85.29% (85.24% to 85.34%) | 68.19% (67.44% to 68.88%) |
| LoRA, real+synth | 69.26% (69.03% to 69.55%) | 85.25% (85.13% to 85.32%) | 70.14% (68.66% to 70.88%) |
| real+synth minus real | +0.20 pp (per seed: +0.75 pp, -0.53 pp, +0.37 pp) | -0.05 pp (per seed: -0.16 pp, +0.05 pp, -0.02 pp) | +1.95 pp (per seed: +2.65 pp, +1.22 pp, +1.99 pp) |

### weather: F1 per class

| class | true images | LoRA, real | LoRA, real+synth |
| --- | --- | --- | --- |
| clear | 5,346 | 92.83% (92.77% to 92.90%) | 92.90% (92.79% to 93.03%) |
| overcast | 1,239 | 77.22% (77.09% to 77.31%) | 77.26% (77.08% to 77.38%) |
| partly cloudy | 738 | 66.38% (65.86% to 67.09%) | 66.96% (66.58% to 67.15%) |
| rainy | 738 | 79.47% (79.25% to 79.74%) | 79.15% (78.96% to 79.28%) |
| snowy | 769 | 83.41% (83.16% to 83.69%) | 83.25% (82.85% to 83.69%) |
| foggy | 13 | 15.08% (13.79% to 17.65%) | 16.05% (15.38% to 17.39%) |

### timeofday: F1 per class

| class | true images | LoRA, real | LoRA, real+synth |
| --- | --- | --- | --- |
| daytime | 5,258 | 94.81% (94.76% to 94.89%) | 94.82% (94.77% to 94.85%) |
| night | 3,929 | 98.54% (98.53% to 98.57%) | 98.53% (98.53% to 98.53%) |
| dawn/dusk | 778 | 62.52% (62.44% to 62.66%) | 62.39% (62.02% to 62.59%) |

### scene: F1 per class

| class | true images | LoRA, real | LoRA, real+synth |
| --- | --- | --- | --- |
| city street | 6,112 | 84.35% (84.23% to 84.47%) | 84.40% (84.36% to 84.49%) |
| highway | 2,499 | 75.09% (74.66% to 75.47%) | 75.16% (74.86% to 75.50%) |
| residential | 1,253 | 65.22% (65.14% to 65.28%) | 65.03% (64.43% to 65.35%) |
| parking lot | 49 | 59.52% (55.28% to 62.61%) | 59.87% (57.85% to 63.64%) |
| tunnel | 27 | 72.55% (68.66% to 79.31%) | 75.97% (73.02% to 80.70%) |
| gas stations | 7 | 52.38% (50.00% to 57.14%) | 60.39% (57.14% to 62.50%) |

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
