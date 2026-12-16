# How far two reviewers of the label disagreements agree

The sample of disagreements between zero-shot labels and the dataset (role `test`) was answered by one person, and by a model, `gemini-4-neon-high`. Both were asked the same questions about the same captioned pictures (`configs/error_analysis.yaml`), neither was given the other's answers nor the key. This report compares the two on the items both answered. Whether the second reviewer's answers can stand in for the first's on the items only the second answered is a question this comparison bears on only as far as those items are like the ones compared.

- Items answered by the first reviewer: 83; by the second: 201; by both: 83.
- By label type, the items both answered are 8 `scene`, 8 `timeofday`, 67 `weather`; the items only the second answered are 59 `scene`, 59 `timeofday`.
- *Same answer* is the share of items on which both gave the same answer. *Kappa* (Cohen's) sets that share against what two reviewers would reach by chance if each kept their own mix of answers: 1 is full agreement, 0 is chance. The range after it is a 95% percentile bootstrap interval over the items both answered: it describes how much this overlap, as a finite set of items, pins the number down, and nothing about other items. A label type with fewer than 30 items both answered gets counts only, no percentage and no kappa.

## Which label fits

| label type | items both answered | same answer | same answer % | kappa |
| --- | --- | --- | --- | --- |
| all label types | 83 | 41 | 49 | 0.33 (0.20 to 0.46) |
| scene | 8 | 5 | too few items | too few items |
| timeofday | 8 | 3 | too few items | too few items |
| weather | 67 | 33 | 49 | 0.32 (0.17 to 0.47) |

Items by the first reviewer's answer (rows) and the second's (columns), all label types together:

| first \ second | only the dataset's label fits | only the model's label fits | both fit | neither fits | cannot tell from the frame | all |
| --- | --- | --- | --- | --- | --- | --- |
| only the dataset's label fits | 14 | 8 | 9 | 1 | 1 | 33 |
| only the model's label fits | 2 | 17 | 5 | 0 | 3 | 27 |
| both fit | 1 | 1 | 1 | 0 | 0 | 3 |
| neither fits | 2 | 1 | 0 | 3 | 4 | 10 |
| cannot tell from the frame | 1 | 2 | 1 | 0 | 6 | 10 |
| all | 20 | 29 | 16 | 4 | 14 | 83 |

Where each of the two named exactly one of the labels as fitting, they named the same one on 31 of 41 items (all label types); 4 of 4 items (scene); 2 of 2 items (timeofday); 25 of 35 items (weather).

## The main reason the choice is hard

| label type | items both answered | same answer | same answer % | kappa |
| --- | --- | --- | --- | --- |
| all label types | 83 | 30 | 36 | 0.19 (0.07 to 0.30) |
| scene | 8 | 4 | too few items | too few items |
| timeofday | 8 | 3 | too few items | too few items |
| weather | 67 | 23 | 34 | 0.17 (0.04 to 0.30) |

## Conditions of the picture

Items on which a condition was marked, all label types together.

| condition | first reviewer | second reviewer | both |
| --- | --- | --- | --- |
| `glare` | 1 | 17 | 1 |
| `dark` | 17 | 29 | 17 |
| `blur` | 1 | 22 | 1 |
| `windshield` | 0 | 53 | 0 |
| `blocked` | 0 | 3 | 0 |
| `other` | 15 | 3 | 2 |

## What this does and does not show

- It compares one reviewer with one other, once. It does not say which of them is right on an item where they differ, and it is not a measure of the dataset or of the reviewed model.
- The items both answered are those the first reviewer got to, in the order of the sheet, not a random part of the sample; a label type with few such items says little about that label type, and agreement on one label type says nothing measured about another.
- A low kappa on *which label fits* means that the second reviewer's shares of outcomes cannot be read as what the first would have found on the other items. They remain a description of what the second reviewer answered.
- The vocabulary leaves room for judgement (`both` against one label, `neither` against `unclear`); part of the difference is two readings of the same question.
