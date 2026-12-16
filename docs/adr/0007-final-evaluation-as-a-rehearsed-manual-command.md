# 7. The test role is evaluated by a rehearsed command, outside the pipeline

Status: accepted; the evaluation of the pipeline on the test role was run once. A second
read, for fine-tuned models, followed later (last section).

## Context

The labels of the test role are kept for one evaluation of the pipeline
([ADR 3](0003-official-splits-as-fixed-roles-with-a-locked-test-set.md)). By the time it
runs, everything it applies has been fixed on other labels: the encoder
([ADR 5](0005-image-encoder-chosen-on-dev.md)), the prompt set
([ADR 6](0006-prompt-set-frozen-on-dev.md)), one confidence scale per label type
(`reports/calibration.json`), two sets of acceptance thresholds (`reports/triage.json`,
chosen on `dev`, and `reports/triage_pool.json`, chosen on the training pool), the
retrieval queries (`configs/queries/`, pinned by a digest), the procedure of the linear
probes (`configs/probe.yaml`), and what a reviewer of the wrong labels will be asked
(`configs/error_analysis.yaml`).

Two things can go wrong with a one-time evaluation that cannot go wrong with the steps
before it:

- **The code that runs it is new.** Every earlier step was run many times on `dev` and its
  output was read, questioned and reviewed. An evaluation that is only ever run on the test
  role is run for the first time when it counts. If it applies a threshold to the wrong
  confidence or drops other images than the earlier steps did, the number is wrong and
  there is nothing to compare it with. Fixing the bug afterwards means a second look.
- **A pipeline runs things again.** Every other result here is a DVC stage, which is run
  again whenever one of its inputs changes. That is the point of a stage, and the opposite
  of "once".

## Decision

One script, `scripts/final_eval.py --role <role>`, evaluates any role. It chooses nothing
from the labels of the role it evaluates: scales, thresholds, query set and settings come
from the records and configs named above and are applied with the functions the earlier
steps use. The linear probes are fitted as before on training-pool labels, with the frozen
procedure, and scored on the evaluated role; the strength of each probe is chosen by that
procedure during the run, by cross-validation inside the training-pool labels.

**On the two open roles it is a rehearsal, and a pipeline stage** (`final_rehearsal`). The
earlier records already hold numbers for `dev` and for the training pool. The script
computes them through its own path and compares them with the records:

- the calibration measures with their intervals, under the encoder's scale and the fitted one;
- what every acceptance rule of both threshold sets accepts and gets right, and what
  accepting everything gives;
- every retrieval number, including the scores on random parts of a pool;
- on `dev`, the scores of the frozen prompt set, its printed tables (confusion matrices,
  per-class precision, recall and F1) as the tuning report holds them, the summary of the
  linear probes, and every single probe with its strength, its confusion matrix and the
  digests of the arrays it was fitted and scored on. The probes of the earlier step are
  looked up in a copy of its cache; one that is not found there is a difference.

The comparison is exact, with no tolerance, because both sides are computed on the same
machine by the same functions from the same inputs; where an earlier record rounded, the
same rounding is applied. Values that the script only reads from a record or a config and
hands on (scales, thresholds, targets, and the retrieval settings `k`, `size` and `draws`)
are checked to be unchanged and are not counted as compared. One difference stops the run
before anything is written.

**On the test role it is a command run by hand.** In this order, and before any label of
any role is read, it requires:

1. `--unlock-test` and a `--purpose`, which goes to the access log; nothing is opened
   without them;
2. to be started in the repository root, so that the commit git reports is this
   repository's, and to write to `reports/` and nowhere else, so that the files of an
   earlier attempt cannot be somewhere the next run does not look;
3. a path for one row per image and label type (truth, label, confidence), which the
   review of wrong labels needs and which could otherwise be had only by reading the
   labels again. The path and the name the table is written under first have to be new
   (a link that leads nowhere counts as in use), and inside the repository both have to be
   ignored by git, because the table holds labels of the test role;
4. that nothing of an earlier evaluation of the role exists: no report, no record, neither
   of the names these two are written under first, and no attempt marker (below);
5. a commit and a clean working tree, as reported by git; "unknown" is refused;
6. both sets of thresholds, one chosen on each of the two open roles;
7. the records of both rehearsals, each for its own role, each stating the values it
   compared, and each carrying the same digests as this run: SHA-256 of every frozen file
   as read (configs, prompt set, query set, the calibration, triage and retrieval records,
   the reviewer's protocol, `uv.lock`) and one digest over all Python files of the package
   and the script;
8. embeddings that list exactly the images of the role, checked against the image ids,
   which are open;
9. that a file can be created in every directory the run writes to: `reports/`, the
   directory of the table, and the role's own cache of fitted probes. Each is made if it
   is missing and a file is created in it and removed, so that a place that takes no file
   stops the run here and not when the first result is to be saved;
10. that the loader could hand the labels out, as far as that shows without reading one:
    the store names the file of the role, the file opens, and the access log can be opened
    for appending. Whether the bytes are the published ones is left to the loader, which
    finds out by reading; a file changed since the last build would stop the run after
    the marker and before a label is returned.

Immediately before the labels are read it creates `reports/final_test.attempt.json`
exclusively: of two runs started together, one creates it and the other stops. The marker
stays whatever happens next, so a run that fails after the read is not silently followed
by a second one. Results are written through temporary files and the record last. It
writes `reports/final_test.md` and `reports/final_test.json`, which are committed as
ordinary files, and the table of rows per image.

The digest of the reviewer's protocol in the record is what later shows that the questions
were fixed before any result existed: the script that draws the review sample refuses a
protocol whose digest is not the one in the evaluation's record.

## Alternatives considered

- **A pipeline stage for the test role too.** Reproducible by the same command as
  everything else, but `dvc repro` would read the test labels again after any change to a
  dependency, without anyone deciding to. Rejected.
- **A notebook or a one-off script, run once.** No rehearsal, no record of what code ran.
  Rejected for the first risk above.
- **Evaluate `dev` again and call the agreement a test.** That is what the rehearsal does,
  and it is a check of the code, not a result: the labels of `dev` chose encoder, prompts,
  scales and one set of thresholds, and the labels of the training pool chose the other set
  and fit the probes.
- **Compare with a tolerance.** Needed if the two paths could differ in the last bits. They
  do in one place in principle: the earlier steps drop images without a defined ground
  truth before the matrix product in some measures and after it in others, and a product
  of some rows need not equal the same rows of the full product bit for bit. The script
  follows each earlier step's order and records, per label type, how many score entries
  and how many labels differ between the two orders (`score_entries_differing`,
  `scored_differently`); both rehearsal records hold 0 for every label type. A tolerance
  would hide the day that stops being true.
- **One set of thresholds.** The first version evaluated the thresholds chosen on `dev`
  only. The set chosen on the training pool was added later, after the `dev`-chosen
  thresholds had been checked on the pool and before any model output was scored against a
  label of the test role; both are frozen and both are evaluated, and neither was named
  beforehand as the one to use. The report says so, so that the better of two rows is not
  read as a result chosen in advance.

## Consequences

- The rehearsals show that the script repeats the earlier steps on the two roles where
  that can be checked. They cannot show it for the test role. What the test run does and no
  rehearsal does: pass the unlock to the label loader, create the attempt marker, and fit
  the probes into a cache of its own instead of finding them. These are covered by tests
  on synthetic roles; none is covered on the real data.
- Some properties of the test labels are relied on and cannot be checked by a rehearsal:
  that every label type has images with a defined ground truth, and that the pools of the
  queries are large enough for the parts of `dev`'s size. The committed label-distribution
  report states, from before the lock, that no class share of the test role (the undefined
  class included) differs from the other roles' by more than 1.14 points, which rules both
  out for 20,000 images. A query whose pool is nevertheless smaller than `dev`'s is scored
  without those parts and the report says so.
- Memory was measured on a stand-in, not on the test run itself. Neither rehearsal fits a
  probe (one leaves the probes out, the other finds them finished), so the one step of
  the test run that no rehearsal sizes was run apart from the script: all 48 probes fitted
  into an empty cache and scored on 20,000 rows of open data (the `dev` images and 10,000
  of the training pool) peaked at 2.23 GB of resident memory and took 399 s with 8
  threads, in one run with other jobs on the machine, which has 46 GB.
- The script does not check before the marker everything that could be checked there. Walking
  every statement that runs after the marker leaves these:
  that the store gives a well-formed digest for the label file; that the embeddings have
  one row per image, finite values, and the width of the prompt and query matrices; that
  the training labels hold known classes or `undefined` only; that no name under which
  the probes of the role are saved is in use; and that label file and access log are
  regular files. For the one run these were checked on the machine beforehand, by a
  script that is not part of this repository and reads no label of the test role, and all
  of them held. They are not checks of
  `scripts/final_eval.py`: a later reader has this record's word for them, not a test.
- Not everything in a report was in an earlier record. Nothing is compared for: the
  outcomes of a rule per class, the zero-shot scores on the training pool (the earlier
  steps recorded them for `dev` only), and the wording of the report itself.
- The guards are checks by cooperating code, like the lock itself. Reading the label file
  directly, deleting the marker and the result files, or editing a rehearsal record
  bypasses them. They make a second look a deliberate act that leaves traces (the access
  log, the git history of the result files), not an impossible one.
- "The same code" means the same Python files of this repository and the same `uv.lock`.
  It does not cover the interpreter, the machine, or environment variables that set the
  threads of the numeric libraries outside the probes (the probes take their thread count
  from the frozen config); the rehearsals and the test evaluation are meant to be run one
  after the other, on one machine, in one environment.
- Any change to the package, however unrelated, makes the rehearsals stale and has to be
  followed by `dvc repro final_rehearsal` (about a minute) and a commit before the test
  role can be evaluated.
- A run that fails after the labels were read leaves the marker and no result. Running
  again then means deleting the marker by hand, and the report of that run has to say so.

## The run

The command was run at commit `479b1ca`, from a clean tree, after both
rehearsals had passed on that commit's code and frozen files and after the hand check
named above. It finished without an error and wrote `reports/final_test.md`,
`reports/final_test.json` and the table of rows per image; the marker
`reports/final_test.attempt.json` and one new entry in `splits/test_access_log.jsonl`
are from the same run. All 48 probes were fitted, none was found in a cache.

- It took 47 min 36 s of wall time and 5,667 s of processor time, with a peak of 2.85 GB
  of resident memory. For about 43 of those minutes four probes were completed; the
  stand-in run had fitted all 48 in 399 s. The kernel log of the machine shows two
  resynchronisations of its clock with the host in that window, which is what a paused
  host leaves behind; the pause itself was not observed, so the cause is not established.
  The record states 8 threads for every pool the probes ran under, as configured.
- The rehearsal records are renewed whenever the package changes. The ones that preceded
  the run are those of commit `479b1ca`; their digests are the ones in
  `reports/final_test.json`. Later rehearsal records carry the digest of later code and
  are no statement about the run.
- The script will not evaluate the test role again while the marker or a result exists.

## Later: a second read of the test labels

The test labels were read a second time, for another question: six fine-tuned models (two
arms, three seeds), evaluated together by `scripts/eval_lora.py`
([report](../../reports/lora_test.md)). It follows the idea above with less machinery:
the settings were committed before training, the script was run on `dev` first and had to
reproduce the committed zero-shot numbers there, the labels were read once through the
lock, and the script refuses to run again. The record and the marker of the evaluation
described above were not touched.

Every further use of the test role makes its numbers a little less of a test. This was
the second use; the access log lists both.
