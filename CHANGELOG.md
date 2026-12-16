# Changelog

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-15

The first public version. Everything below was built before it; the development history is
not part of the public repository, which starts from one commit of the finished tree.

### Added

- Data: checksum-verified unpacking of the BDD100K archives, flat label tables with
  schemas and value contracts, fixed data roles with a locked and access-logged test role
  ([ADR 3](docs/adr/0003-official-splits-as-fixed-roles-with-a-locked-test-set.md)).
- Embedding store: sharded, resumable, tied to the identity of its encoder
  ([ADR 1](docs/adr/0001-offline-batch-with-a-compute-once-embedding-store.md),
  [ADR 4](docs/adr/0004-embedding-store-format-and-identity.md)); comparison of three
  encoders and three resize modes on `dev`
  ([ADR 5](docs/adr/0005-image-encoder-chosen-on-dev.md)).
- Zero-shot labels of weather, time of day and scene type with versioned prompt sets and
  a freeze rule fixed in advance
  ([ADR 6](docs/adr/0006-prompt-set-frozen-on-dev.md)); linear probes at several label
  budgets.
- Confidence: temperature scaling per label type, calibration measures, acceptance
  thresholds with and without a guard, chosen on either open role and checked on the other.
- Retrieval of rare scenarios by text query, with ground truth from attributes and box
  counts, precision and lift at k.
- Final evaluation as a rehearsed manual command
  ([ADR 7](docs/adr/0007-final-evaluation-as-a-rehearsed-manual-command.md)); review of
  model–dataset disagreements by a person and, reported apart, by a model.
- Throughput measurement in stages on an idle GPU, with ONNX Runtime and TensorRT in a
  second locked environment
  ([ADR 8](docs/adr/0008-throughput-measured-by-hand-in-stages-with-runtimes-locked-apart.md));
  container images; Terraform for one cloud batch run and its cost.
- The table of automatic scene labels of the two open roles, with one acceptance rule
  named in `configs/catalog.yaml`.
- Synthetic frames of rare conditions: recipes over real frames of the training pool,
  Stable Diffusion 1.5 steered by depth and edge maps (ControlNet), a check by a second
  model that keeps a frame only if it names every label the frame carries; a third
  locked environment for the models involved.
- Fine-tuning of the image tower with low-rank adapters against the class vectors of the
  frozen prompt set, focal loss, a sampler that draws every class equally often with and
  without synthetic frames; three seeds per arm, evaluated on the test role once.
- Continuous integration on GitHub Actions: `uv run poe check` on a machine without GPU
  and datasets, the commit hooks on every file, a secrets scan over every commit, and
  validation of the Terraform configuration.
