# Layout of the repository

What every module is for. The [README](../README.md) holds the short version.

```
src/dsm/
  schemas.py          Arrow schemas for every table, enforced at write time
  contracts.py        value-level contracts on the ground-truth tables (Pandera)
  locking.py          advisory file locks shared by the writers below
  data/archives.py    checksum-verified, transactional, locked, path-safe archive extraction
  data/bdd.py         BDD100K label files -> image table and box table
  data/splits.py      data roles, manifest verification, test-label lock and access log,
                      atomic-or-refused publication of the label store
  data/bdd_report.py  label-distribution report over the open roles
  data/training.py    JPEG overlap audit and the exclusions applied before fitting
  data/folds.py       a validation fold inside the training pool, fixed by a hash and a record
  embed/spec.py       identity of an encoder: architecture, weights, resize mode
  embed/encoder.py    strict loading of a pretrained open_clip model; image and text encoding
  embed/store.py      sharded, resumable, verifiable embedding store
  embed/source.py     where the images of an extraction came from, as part of a store's identity
  embed/extract.py    extraction loop: decode, batch, encode, write shard by shard
  embed/job.py        one batch job: its steps, and the record of its attempts
  embed/cost.py       what a job cost, from its record and a price list
  label/prompts.py    versioned prompt sets
  label/zeroshot.py   zero-shot classification from stored embeddings (CPU)
  label/evaluate.py   per-label-type scoring against ground truth
  label/selection.py  candidate comparison with a paired bootstrap
  label/textstore.py  prompt embeddings on disk, tied to model, prompt version and encoding
  label/tuning.py     comparison of prompt versions and the freeze rule
  label/probe.py      linear probes at several label limits, resumable per probe
  label/probe_report.py  the report on a run of linear probes
  calib/temperature.py  temperature scaling, calibration errors, reliability bins
  calib/evaluate.py   one fit, measured in-sample, cross-fitted and on a second role
  calib/report.py     calibration report and the record later steps read the scales from
  calib/figure.py     reliability diagram
  calib/inputs.py     zero-shot scores of a role next to its ground truth
  triage/policy.py    acceptance thresholds: plain and guarded, one or per class
  triage/evaluate.py  thresholds chosen on one role, measured there and on a second one
  triage/report.py    triage report and the record of thresholds
  triage/figure.py    accuracy of the accepted labels against coverage
  retrieval/queries.py  text queries and their ground truth from attributes and box counts
  retrieval/store.py  query-sentence embeddings on disk, tied to model and query version
  retrieval/metrics.py  precision, recall and lift at k with ties; bootstrap over the pool
  retrieval/evaluate.py  every query ranked and scored on one pool
  retrieval/report.py  retrieval report and record
  retrieval/figure.py  share of relevant images in the pool and among the first results
  final/frozen.py     scales and thresholds read back from the earlier records, and digests
  final/evaluate.py   the frozen choices applied to the labels of one role
  final/rehearsal.py  exact comparison with what earlier records hold for an open role
  final/report.py     report and record of one role
  review/protocol.py  what a reviewer of disagreements is asked, and the answers allowed
  review/sample.py    stratified draw of disagreements; sheet for the reviewer and key
  review/sheets.py    captioned pictures and one page of all items
  review/tally.py     a filled sheet checked, joined with the key and counted
  review/report.py    report and record of a review: counts only
  review/rater.py     what a model is asked as a second reviewer, and the check of its answer
  review/agreement.py share agreed and Cohen's kappa of two reviewers, and their report
  eval/metrics.py     confusion matrix, precision, recall, F1, baselines, bootstrap intervals
  bench/config.py     runs of the throughput measurement and what makes a setting valid
  bench/clock.py      stage clock that waits for the device at every stage end
  bench/gpu.py        utilisation and memory of one device, sampled while a pass runs
  bench/passes.py     the timed loops: files to store, loader alone, model path alone
  bench/backends.py   the image tower in PyTorch, plain or compiled
  bench/accel.py      ONNX export, ONNX Runtime and TensorRT (second environment only)
  bench/quality.py    embeddings and zero-shot labels of a run against the baseline
  bench/series.py     where a result lives, what it was measured from, when it counts
  bench/report.py     checks that the results belong together and writes the report
  catalog/settings.py   per-attribute acceptance rules from configs/catalog.yaml
  catalog/semantics.py  automatic labels as a table: label, confidence, accepted or not
  synth/recipe.py     configs/synth.<version>.yaml and the list of frames it asks for
  synth/cache.py      verification of generation inputs, images, replies and kept frames
  synth/check.py      the question a second model is asked about a frame, and its verdict
  synth/report.py     generated and kept frames, per recipe and per label type
  finetune/config.py  configs/lora.<version>.yaml: the fixed settings of fine-tuning
  finetune/records.py  weight verification, dev checks and the single test attempt
  finetune/lora.py    low-rank adapters on the attention weights of the image tower
  finetune/loss.py    focal loss that leaves out images without a label
  finetune/sampling.py  class first, then an image: equal class draws in both arms
  finetune/evaluate.py  embeddings of a fine-tuned model scored by the zero-shot code;
                      the two arms compared seed by seed
  runinfo.py          what produced a result: commit, lock hash, library versions, GPU
  reporting.py        small helpers for writing Markdown reports
  tracking.py         local MLflow experiment tracking
configs/              candidate models, selected encoder, prompt sets, probe, calibration,
                      triage and retrieval settings, query sets, review protocol,
                      runs of the throughput measurement, the synthesis recipes,
                      the fine-tuning settings
envs/accel/           second locked environment: the main one plus ONNX, ONNX Runtime
                      and TensorRT
envs/gen/             third locked environment: the main one plus the diffusion library
                      and OpenCV, for generating and checking synthetic frames
docker/Dockerfile     the two images: the embedding job, and the throughput measurement
infra/gcp/            Terraform for one cloud run, and the start-up script of its machine
scripts/              thin command-line entry points used by the pipeline
dvc.yaml              pipeline: unpack, tables and reports, embeddings, model comparison,
                      prompt tuning, probes, calibration, triage, retrieval, rehearsals
                      of the final evaluation, the table of automatic scene labels
docs/adr/             architecture decision records
docs/data.md          where the data comes from and how it is handled
reports/              generated reports, aggregate numbers only
```
