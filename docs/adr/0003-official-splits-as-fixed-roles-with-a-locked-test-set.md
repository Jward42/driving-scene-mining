# 3. Official BDD100K splits as fixed roles, with locked test labels

Status: accepted (revised, see "Revision")

## Context

The pipeline has things that are tuned (model choice, prompts, temperature, accept
thresholds, the choice of retrieval queries) and numbers that are reported. If the same
labels serve both purposes, the reported numbers are optimistic.

The original intention was to carve a small development set out of the training images and
report on the official validation set, on the assumption that official test labels are not
public. The downloaded label package turned out to contain labels for all three official
splits: 70,000 train, 10,000 val, 20,000 test images, each with weather, scene, time-of-day
and 2D boxes.

Rare classes are very rare: `foggy` is under 0.2% of images, `gas stations` under 0.1%.

## Decision

Use the official splits directly as three roles:

| Role | Official split | Images | Used for |
| --- | --- | --- | --- |
| `probe_train` | train | 70,000 | training linear probes; later also fine-tuning and the sources of synthetic frames |
| `dev` | val | 10,000 | everything that is tuned |
| `test` | test | 20,000 | final numbers only |

Code refers to roles, never to official split names. A manifest with per-role counts and
SHA-256 checksums of the image ids is committed (`splits/manifest.json`); every load is
verified against it, so a stale or wrongly generated file cannot hand a held-out image to a
development job under a held-out ID.

Different IDs can contain the same JPEG. The `audit_splits` stage hashes the bytes of
all images without opening labels and checks the training copies shared with either
held-out role against the exclusions in `dsm.data.training`. A change stops the pipeline.
One training copy matches test. We exclude it before probe sampling, training-pool
threshold selection and assignment to the LoRA folds used for training and synthesis.
Official membership, embedding coverage and scoring populations stay unchanged.

What is locked is the test role's **labels**, not its image ids. Embedding or labeling test
images without their ground truth cannot leak anything, and locking ids would only fill the
log with noise. Ground-truth tables are stored one file per role. `dsm.data.splits.load_labels`
refuses the test role unless called with `unlock_test=True` and a stated purpose, reads and
verifies the table, and only then appends the read to `splits/test_access_log.jsonl`.

`scripts/build_bdd_tables.py` is the one program that reads raw test labels, because it has
to write the test-role file. What it publishes about them, in the report and on the console,
is limited to one aggregate per attribute: the largest difference in any class share between
roles. That number answers "is the test role distributed like the others" (it is: at most
1.14 points) without tabulating any class count on test. The public label parser refuses
the held-out split; the build command uses a separate entry point that exists for it alone.

On load, a label table is checked before it is returned: image labels must cover exactly the
ids the manifest pins for the role, and the box table must carry exactly the number of boxes
per image that the image labels of the same role declare.

Two manifests with different jobs:

- `splits/manifest.json`, committed, pins **membership**: which image ids belong to which
  role. It never changes.
- `artifacts/bdd100k/store.json`, written by each build and tracked by DVC, pins the
  **files of that build**: the SHA-256 of the role table and of every per-role label file.
  It is removed before the files are switched and written again last, and loaders refuse
  any file it does not list. A rebuild that fails part-way therefore leaves a store that
  refuses to load, instead of new image labels next to old box files.

## Consequences

- No random seed is involved, so anyone with the dataset reproduces the exact split.
- `dev` is five times larger than the 2,000 images first planned, which matters for rare
  classes. It is still small for the rarest ones, so per-class thresholds for those classes
  are unreliable and will be reported as such.
- `test` is twice the size first planned, which narrows confidence intervals.
- Retrieval queries are chosen from `dev` support. A query may turn out to have too few
  positives on `test` for a meaningful percentage; that is reported as a count, not hidden.
- The lock is a convention enforced in our own loader, not a security boundary. Code that
  opens the test-role Parquet file directly bypasses it. The access log makes honest use
  auditable; it cannot prevent misuse.
- One log entry means "a verified test-role table was about to be returned to the caller".
  A process killed between the read and the append leaves no entry, and a caller that
  passes its own log path writes elsewhere. Making every physical read durable would need a
  service in front of the files, which this project does not have.

## Revision

The first version of this decision locked image ids rather than labels, stored all roles in
one label table, and its exploration report tabulated class counts and rare-combination
counts for the test role next to the others. That
put held-out statistics into a routine report: choosing retrieval queries by whether they
have "enough" test positives would be a decision made on test labels.

That report was generated and committed before the fix (it remains in the history of the development repository), so
the exposure is recorded as the first entry of `splits/test_access_log.jsonl`. At that time
no model output existed and no prompt, threshold or query had been chosen. Query selection
uses `dev` counts only.

One departure from that last sentence: when the retrieval queries of `configs/queries/q1.yaml`
were picked, the label counts of the training pool were printed next to those of `dev`. No
model output was involved and the test role was not read, but the training pool is therefore
not a pool whose label counts were unseen when the list was made. The query file and the
retrieval report say so.

A smaller path of the same kind turned up afterwards: the build command printed the box
count over all three roles, and the report printed the counts of the two open roles, so the
test-role box count followed by subtraction. The command now prints open-role counts only,
a test runs it on two label sets that differ only in test-role boxes and requires identical
output, and the exposure is the second entry of the access log.

A further check found that a rebuild interrupted while switching files could leave new image
labels next to old box files with identical per-image counts, which every check then in
place would have accepted. The store manifest described above closes that.
