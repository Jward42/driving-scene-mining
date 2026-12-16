# Data

Nothing from the datasets is stored in this repository. `data_sources.json` lists the
archives the code expects, with the size and SHA-256 of each file as downloaded, so that a
second download can be checked against the first.

## BDD100K

- Download page: <http://bdd-data.berkeley.edu/download.html> (requires agreeing to the
  license shown on that page; the license permits educational, research and not-for-profit
  use).
- Items used: "100K Images" and "Labels".
- What the label package contains, as measured by `scripts/build_bdd_tables.py`:
  100,000 images (70,000 train / 10,000 val / 20,000 test), each with three image-level
  attributes (`weather`, `scene`, `timeofday`) and 2D boxes in ten categories. See
  `reports/bdd100k_label_distribution.md`, which covers the two roles that may be looked at.
- The labels are used only to score the pipeline. No labeling step reads them.

## Layout after unpacking

```
data/raw/
  bdd100k/images/100k/{train,val,test}/*.jpg
  bdd100k/labels/100k/{train,val,test}/*.json
```

Place the archives under `data/raw/` at the paths given in `data_sources.json`, then run
`uv run dvc repro` (or `uv run python scripts/unpack_data.py`). Unpacking

- opens each archive once, so the bytes whose checksum was verified are the bytes extracted;
- accepts only regular files and directories with paths that stay inside the target;
- extracts into a temporary directory that is renamed into place on success;
- holds a lock per destination, so two runs cannot interfere;
- writes a marker (`.extraction.json`) with the archive checksum and an inventory of the
  result: file count, total size, and a digest over every relative path with its type and
  size.

A directory is reused only if the archive still has the recorded checksum and the directory
still has the recorded inventory. Anything else is an error that names the directory; the
tool never deletes data on its own.

What the inventory catches: missing, extra, renamed and resized files, and files or
directories replaced by links. What it does not: an edit that keeps a file's size, because
contents are not re-read on every run. The DVC hash of the directory does change in that
case and re-runs the stages downstream. Other limits: POSIX and a case-sensitive file system
are assumed, and opening the archive once protects against the path being replaced during a
run, not against another program overwriting the same file in place.

## Versioning

Archives and derived tables are tracked with DVC. Git holds only the small pointer files
(`*.dvc`, `dvc.lock`); the DVC cache and remote live outside the repository. The pipeline
in `dvc.yaml` records which inputs produced which outputs, so `uv run dvc repro` rebuilds
anything that is out of date and nothing that is not.

## Handling rules

- Ground truth is stored one file per role under `artifacts/bdd100k/`. Test-role labels are
  read only through `dsm.data.splits.load_labels` with an explicit unlock; see ADR 3.
- The files of one build are published together: `store.json` lists the SHA-256 of each and
  is written last. Loaders refuse a file that is not the one listed, so an interrupted
  rebuild is an error, never a mixture of old and new tables.
- Dataset files and anything containing dataset images stay under `data/`, `artifacts/` or
  other git-ignored paths. A pre-commit hook rejects commits that touch those paths.
- Reports committed to the repository contain aggregate numbers only.
