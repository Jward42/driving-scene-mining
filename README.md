# Driving Scene Mining

A batch pipeline over a public driving dataset (BDD100K, 100,000 images). Every image is
embedded once with a pretrained vision-language model. Scene labels (weather, time of day,
scene type), their confidence, an accept-or-review decision and text-query retrieval of
rare scenarios are all computed from the stored embeddings on a CPU.

Two further steps ask whether the rare classes, where zero-shot labels are weakest, can be
improved. Frames of rare conditions (a foggy night, a rainy dusk) are synthesized with a
diffusion model that keeps the layout of a real frame, and a second model decides which
of them to keep. The image tower is then fine-tuned with low-rank adapters, once on real
images only and once with the kept frames added, and the two are compared on real test
images.

The methods are existing ones. The work here is the engineering around them and the
evaluation: what was measured, under which conditions, and what the numbers do not show.

## How the parts fit

```mermaid
flowchart LR
  IMG["BDD100K images<br/>100,000"] --> EMB["Embedding store<br/>GPU, once per image<br/>sharded, resumable"]
  EMB --> ZS["Zero-shot labels<br/>CPU, frozen prompts"]
  ZS --> CAL["Confidence<br/>scale fitted on dev"]
  CAL --> TRI["Accept or review<br/>guarded thresholds"]
  TRI --> LAB["Scene label table"]
  TRI --> REV["Review of disagreements<br/>by a person and a model"]
  EMB --> RET["Retrieval by text query"]
  EMB --> PRB["Linear probes"]
  GT["Dataset labels"] -. "scoring only,<br/>test role locked" .-> ZS
  IMG --> SYN["Synthetic frames<br/>SD 1.5 + ControlNet<br/>depth and edges of a real frame"]
  SYN --> CHK["Check by a second model<br/>kept if every label is confirmed"]
  IMG --> FT["LoRA on the image tower<br/>text side frozen"]
  CHK --> FT
  FT --> CMP["Real only vs real + synthetic<br/>3 seeds each, scored like ZS"]
```

The design rests on one split ([ADR 1](docs/adr/0001-offline-batch-with-a-compute-once-embedding-store.md)):
the expensive step, running the image encoder, is done once and its output is stored;
everything that is tuned afterwards (prompts, confidence scales, thresholds, queries,
probes) reads the store and runs in seconds on a CPU. The price is that a new encoder means
embedding everything again, and that nothing here answers a request in real time.

### One synthesis step

![Two source photographs, their depth maps and edges, and the frames synthesized from them](docs/img/synthesis.jpg)

Left: a real photograph. Middle: what steers the diffusion model, the depth map (left
half) and the edges (right half) of that photograph. Right: the frame generated for the
named weather and time of day. The layout stays; light and weather come from the prompt.

The two photographs are not from BDD100K, of which nothing is stored in this repository.
They are dashcam frames from Wikimedia Commons, dedicated to the public domain (CC0 1.0)
by their author, user Mjrmtg
([first](https://commons.wikimedia.org/wiki/File:Florida_I95nb_FL9B_sb_overpass_dashcam.jpg),
[second](https://commons.wikimedia.org/wiki/File:North_Valdosta_Rd_US41_NB_Foxborough_Ave_intersection,_dashcam.jpg)),
cropped. The figure is an illustration made by `scripts/synth_figure.py` with the settings
of the measured run; its two frames are not part of that run.

## Results

Each row is measured by a command in this repository; the linked report states the
conditions in full, and [docs/results.md](docs/results.md) walks through all of them.
Rows are from the one evaluation of the frozen pipeline on the test role (20,000 images)
unless they say otherwise; the fine-tuning row is from the one evaluation of
the fine-tuned models on the same role. Intervals are 95%.

**Training overlap in the published results.** A later SHA-256 audit found one
byte-identical JPEG in train and test under different IDs. The test results for probes,
training-pool thresholds and LoRA predate its exclusion. The updated pipeline excludes
the training copy from fitting and keeps all 20,000 test images. Neither test evaluation
was repeated.

| What | Result | Conditions | Report |
| --- | --- | --- | --- |
| Zero-shot accuracy | weather 71.52% (70.83 to 72.26), time of day 91.96% (91.59 to 92.35), scene 72.00% (71.39 to 72.60) | no labeled image used; always answering the majority class gives 60.91%, 52.34%, 61.74% | [final_test](reports/final_test.md) |
| Zero-shot macro F1 | 47.84%, 82.18%, 44.94% | same order; the rare classes pull weather and scene far below their accuracy | [final_test](reports/final_test.md) |
| Linear probe, macro F1 | 63.39%, 83.23%, 69.82% with every labeled image; 52.24%, 79.29%, 51.02% with 200 per class | fitted on training-pool labels; 50 per class do not beat the prompts | [final_test](reports/final_test.md) |
| Calibration error (ECE) | scene 7.76% to 2.00%, time of day 1.73% to 0.92%, weather 3.79% to 3.90% | one scale per label type fitted on `dev`; no measurable change for weather | [final_test](reports/final_test.md) |
| Accepting labels by confidence | thresholds with a guard reached their target in 16 of 18 cases, thresholds without in 12 of 32 | a case is a label type at a target of 90%, 95% or 99% in which anything was accepted; e.g. time of day at the 95% target: 88.15% of labels accepted at 96.85% accuracy | [final_test](reports/final_test.md) |
| Retrieval of rare scenarios | 56 of the first 100 results relevant, where random draws would hold 1.6 | ten text queries, first 10 results each; ground truth from attributes and box counts | [final_test](reports/final_test.md) |
| Where model and dataset disagree | the dataset's label alone fits in 42.8% of weather disagreements, the model's alone in 27.3%, neither in 15.3% | one person, 67 sampled items, weighted to 5,030 disagreements; shares uncertain by about 10 points | [error_analysis](reports/error_analysis.md) |
| A model as second reviewer | agrees with the person on 49% of 83 items, kappa 0.33 (0.20 to 0.46) | reported apart, not used in place of the person | [agreement](reports/error_analysis_agreement.md) |
| Throughput, local GPU | 198 images/s in full precision with small batches; 539 as the pipeline runs (half precision, 16 decoding processes); 733 with `torch.compile`; 919 with TensorRT | one RTX 4090, idle; median of three passes over 20,480 images, files to store; the faster settings change the zero-shot label of at most 31 images of a label type (of 8,843 to 9,965) | [throughput](reports/throughput.md) |
| Throughput, cloud GPU | 43 images/s in full precision with batches of 32; 159 in half precision with batches of 256; 204 with `torch.compile`; 220 with TensorRT | one NVIDIA L4; median of two passes over 15,360 images each, files to store; against the first setting, TensorRT changes the zero-shot label of at most 31 images of a label type (of 8,843 to 9,965) and accuracy by at most 0.07 points | [cloud/throughput](reports/cloud/throughput.md) |
| Synthetic frames kept | 924 of 1,700 (54.4%); by recipe from 22.0% (snowy dusk) to 94.7% (tunnel) | one run; a frame is kept when a second model, not told the intended labels, names every label the frame carries; agreement of two models, not a measured label accuracy | [synth](reports/synth.md) |
| LoRA fine-tuning, macro F1 | weather 47.84% (zero-shot) to 70.30% trained on real images and 70.57% with synthetic frames added; scene 44.94% to 68.99% and 69.76%; time of day 82.18% to 85.09% and 85.17% | adapters on the image tower, text side frozen, the zero-shot classifier kept; mean of 3 seeds per arm. Against the linear probe on every labeled image this is 7 points more for weather and no more for scene. The gain from the synthetic frames (+0.27 pp weather, +0.77 pp scene) lies inside the spread between seeds. Per class, tunnel (78.11% to 81.53%, 49 true images) and parking lot (59.86% to 62.08%, 108) are higher with synthetic frames in every seed | [lora_test](reports/lora_test.md) |
| One batch run in the cloud | 100,000 images at 137 images/s; 1.90 US dollars per million images | one NVIDIA L4 on demand; list price times measured time, not an invoice | [cloud_run](reports/cloud_run.md) |

### What the numbers do not show

- **Ground truth is the dataset's annotation.** Where the model and the dataset disagree on
  weather, a reviewer sided with the dataset alone in fewer than half of the sampled cases.
  The accuracies above are agreement with an imperfect label, not a corrected accuracy.
- **One dataset.** All numbers are BDD100K: one camera type, a handful of cities, one set
  of annotation rules. Nothing here says how the frozen prompts, scales and thresholds
  fare on another camera.
- **Single runs.** The frozen pipeline was evaluated on the test role once, by design
  ([ADR 7](docs/adr/0007-final-evaluation-as-a-rehearsed-manual-command.md)), and so were
  the fine-tuned models. The cloud run, the throughput series and the synthesis run are
  one each on one machine.
- **Three seeds.** The comparison of fine-tuning with and without synthetic frames has
  three seeds per arm. Its differences in macro F1 are smaller than the spread between
  seeds and are not evidence of an effect; the two per-class differences named in the
  table rest on 49 and 108 test images.
- **Rates, not latency.** Everything is batch. Nothing here was measured as a service.
- **Synthetic frames are checked by a model, not by people.** The share kept says how
  often two models agree. What the frames are worth is measured only through the
  fine-tuning comparison, on real images.

## How the results are kept trustworthy

- **A test set that is read for final numbers only.** Test labels sit in their own file
  behind an explicit unlock that logs every read. They were read twice for results, each
  time once and for a set of models fixed beforehand: for the frozen pipeline,
  and for the six fine-tuned models together. The final
  evaluation of the pipeline is a manual command that refuses to run until a rehearsal on
  both open roles reproduces every earlier number exactly, and refuses to run twice; the
  evaluation of the fine-tuned models refuses to run before its dev run and refuses to run
  twice ([ADR 3](docs/adr/0003-official-splits-as-fixed-roles-with-a-locked-test-set.md),
  [ADR 7](docs/adr/0007-final-evaluation-as-a-rehearsed-manual-command.md)).
- **Choices fixed before results.** Encoder, prompt set, scales, thresholds and queries
  were frozen on `dev` and the training pool. The rule for freezing a prompt set was
  committed before the scores it was applied to, and the questions of the error review
  before any test result existed
  ([ADR 5](docs/adr/0005-image-encoder-chosen-on-dev.md),
  [ADR 6](docs/adr/0006-prompt-set-frozen-on-dev.md)).
- **Artifacts that know what they are.** An embedding store records model, preprocessing,
  precision, library versions and the archive its images came from, and refuses to be
  continued or read under another identity
  ([ADR 4](docs/adr/0004-embedding-store-format-and-identity.md)). An interrupted extraction
  resumes and ends byte-identical to an uninterrupted one.
- **Measurements with their conditions.** The throughput tool starts a run only on an idle
  GPU, in a process of its own, and a result carries a fingerprint of what produced it. A
  first series measured on a busy card was withdrawn and measured again
  ([ADR 8](docs/adr/0008-throughput-measured-by-hand-in-stages-with-runtimes-locked-apart.md)).
- **Reproducible from the lock files.** Python dependencies are pinned by `uv.lock`, the
  data pipeline by `dvc.lock`, container base images by digest, CI actions by commit.
  A second `dvc repro` with unchanged inputs does nothing.

## Status

| Stage | Scope | State |
| --- | --- | --- |
| 0 | Data ingestion, ground-truth tables, fixed data roles, pipeline skeleton | done |
| 1 | Batch embedding, zero-shot labeling, linear probes | done |
| 2 | Calibration, triage, rare-scenario retrieval, review of disagreements | done; the test role was evaluated once |
| 3 | Throughput, container, one cloud batch run with its cost | done |
| 4 | Table of automatic scene labels, CI, write-up | done |
| 5 | Synthetic frames of rare conditions, LoRA fine-tuning with and without them | done; the fine-tuned models were evaluated on the test role once |

## Data roles

The official BDD100K splits are used as fixed roles ([ADR 3](docs/adr/0003-official-splits-as-fixed-roles-with-a-locked-test-set.md)):

| Role | Official split | Images | Used for |
| --- | --- | --- | --- |
| `probe_train` | train | 70,000 | 69,999 eligible for probe fitting and threshold selection after one exclusion. LoRA and synthesis use 62,997 of these, with 7,002 held for validation (`splits/lora_folds.json`) |
| `dev` | val | 10,000 | choosing the model, prompts, confidence scales, queries and the first set of thresholds; checking the second |
| `test` | test | 20,000 | final numbers only |

The image ids of each role are pinned by SHA-256 in `splits/manifest.json`. Test-role labels sit
in their own file and can be read only through `dsm.data.splits.load_labels` with an explicit
unlock and a stated purpose; every such read is appended to `splits/test_access_log.jsonl`.
Besides the two evaluations, the log holds two entries, both recorded after the fact and
both from before any model output existed: an early version of the exploration report tabulated test-role class
counts, and a command printed a box count from which the number of test-role boxes followed by
subtraction. Both were removed, and both are described in the log and in ADR 3. The
exploration report still states one aggregate that includes the test role (the largest gap in
any class share between roles). The scripts that chose the model and the prompts read `dev`
and `probe_train` labels only.

## Layout

```
src/dsm/
  data/        archive extraction, BDD100K tables, data roles and the test lock
  embed/       encoder loading, the embedding store, the extraction loop, the batch job
  label/       prompt sets, zero-shot classification, prompt tuning, linear probes
  calib/       temperature scaling and calibration measures
  triage/      acceptance thresholds and what they deliver
  retrieval/   text queries, ranking, precision and lift at k
  final/       the frozen choices, the rehearsal and the one evaluation of the test role
  review/      sampling disagreements for review, tallying a person's and a model's answers
  bench/       the throughput measurement and its report
  catalog/     the table of automatic scene labels and its per-attribute acceptance rules
  synth/       recipes for synthetic frames, the check by a second model, the counts
  finetune/    low-rank adapters, focal loss, the class sampler, the comparison of arms
scripts/       thin command-line entry points used by the pipeline
configs/       every setting that was chosen, with the reason next to it
dvc.yaml       the pipeline, from archives to reports
docker/        the two container images
infra/gcp/     Terraform for one cloud run
envs/accel/    second locked environment (ONNX Runtime, TensorRT)
envs/gen/      third locked environment (diffusion model, depth and edge maps)
docs/adr/      architecture decision records
docs/          results in detail, data sources, layout by module
reports/       generated reports, aggregate numbers only
tests/         unit tests; those marked data, gpu or accel need this machine
```

[docs/layout.md](docs/layout.md) says what every module is for.

## Setup

```bash
uv sync --locked        # Python 3.12 environment pinned by uv.lock
uv run pre-commit install
uv run poe check        # format, lint, types, tests with coverage
```

The tests run without datasets or a GPU. CI runs the same command, and the commit hooks on
every file, for each push and pull request ([workflow](.github/workflows/ci.yml)).

## Reproducing

Datasets are not included. Download the archives listed in `data_sources.json` from the official
BDD100K site under its terms, place them at the listed paths under `data/raw/`
(ignored by git), then:

```bash
uv run dvc repro        # verify checksums, unpack, build tables, embed, compare models
uv run poe test-all     # adds the tests that read the built tables or need the GPU
```

The embedding stages need a CUDA GPU and download the pretrained weights on first use.
Everything up to and including `bdd_tables` runs without one
(`uv run dvc repro bdd_tables`).

No stage of the pipeline evaluates anything on the labels of the test role: `bdd_tables`
writes them to their own file, and no later stage depends on that file. The stage
`final_rehearsal` runs the final evaluation on the two open roles and fails if a number
differs from the earlier reports. The evaluation of the test role is a separate command
([ADR 7](docs/adr/0007-final-evaluation-as-a-rehearsed-manual-command.md)). It was run by
hand once and refuses to run again: its report, its record and the marker
it left are committed under `reports/`.

The `audit_splits` stage checks the training exclusions against all 100,000 JPEGs.
The `scene_labels` stage writes automatic labels for both open roles to
`artifacts/semantics/`. The time-of-day default now uses the per-class Wilson thresholds
fitted on `dev` at a 95% target. This default was selected after evaluation from the
published rules (88.15% coverage at 96.85% accuracy). Weather and scene keep their
training-pool rules at a 90% target.

A second `dvc repro` with unchanged inputs does nothing. See [docs/data.md](docs/data.md) for
details and [CONTRIBUTING.md](CONTRIBUTING.md) for the branch and commit conventions.

Reports quote the commit they were made at. Those ids are from the development
repository; the public repository starts from a single commit of the finished tree. The
same holds wherever a document says that something was committed before something else:
the order is that of the development history, which this repository cannot show. The
records published here carry no wall-clock times.

The throughput measurement is not a pipeline stage: its numbers depend on the state of the
machine, so it is run by hand from a clean working tree and its report is committed.

The images are built with `uv run poe docker-build` (Docker with the NVIDIA runtime) and
the Terraform configuration is checked, without creating anything, with
`uv run poe infra-check`. Creating the cloud resources costs money and is not part of any
task here; [`infra/gcp/main.tf`](infra/gcp/main.tf) says what an apply creates.

Synthesis and fine-tuning are not pipeline stages either: they need a GPU for an hour or
two, and their settings are fixed in two files written before the runs.

```bash
uv run poe gen-sync                                 # third environment, pinned by envs/gen/uv.lock
G="uv run --project envs/gen --locked python"
$G scripts/synthesize.py --config configs/synth.s1.yaml --fetch      # weights, once
$G scripts/synthesize.py --config configs/synth.s1.yaml              # 1,700 frames, resumable
$G scripts/check_synthetic.py --config configs/synth.s1.yaml --fetch
$G scripts/check_synthetic.py --config configs/synth.s1.yaml         # the second model's answers
uv run python scripts/report_synth.py --config configs/synth.s1.yaml # reports/synth.md
uv run python scripts/train_lora.py --config configs/lora.l1.yaml    # six models
uv run python scripts/eval_lora.py --config configs/lora.l1.yaml --role dev
```

New runs use `artifacts/synth/verified/<version>` and `artifacts/lora/verified/<version>`.
Use a fresh version for changed inputs. Resume checks the plan, source images, model
revisions, generated files and checker replies. Legacy runs lack these records and are
kept separate. LoRA test evaluation requires `--unlock-test`, a passed development run
with matching inputs and weights, and an unused test attempt. The command claims the
attempt before reading labels. The published reports and access log already block a rerun.

```bash
uv run poe accel-sync                               # second environment, pinned by envs/accel/uv.lock
uv run poe test-accel                               # tests of the other runtimes (GPU)
uv run poe bench                                    # every run of configs/bench.yaml in a process of
                                                    # its own, the loader alone, then the report
```

## License

The code is released under the [MIT license](LICENSE). BDD100K, the model weights and the
images generated from BDD100K frames are not part of this repository and keep their own
terms.
