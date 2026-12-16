# 8. Throughput is measured by hand, cut into stages, with other runtimes locked apart

Status: accepted

## Context

Embedding the images is the one step of the pipeline that needs a GPU
([ADR 1](0001-offline-batch-with-a-compute-once-embedding-store.md)), so it is the step
whose speed decides what a large run costs. Three questions have to be answered with
measurements before anything is made faster: how fast the step is, which part of it sets
that speed, and what a faster variant does to the embeddings.

Four things make such a measurement easy to get wrong.

- A call into the GPU returns when the work is queued, not when it is done. Timing the
  calls charges the model's time to whatever later statement first waits for the device.
- A pass over the data starts with tens of seconds in which worker processes start, and
  then with a stock of batches, up to two per worker, prepared before anything consumed
  them. A short pass measured from its first batch can look fed by a loader that could not
  keep up.
- A faster variant is only a variant of the same step if its output is the same within a
  stated tolerance. Half precision, a compiled graph and another runtime each change the
  numbers a little, and the labels are made from those numbers.
- Other runtimes need packages the pipeline does not use. The main `uv.lock` is an input
  of fifteen pipeline stages and one of the files the evaluated results are pinned to
  ([ADR 7](0007-final-evaluation-as-a-rehearsed-manual-command.md)). Adding a package to it
  marks every one of those stages as stale.

## Decision

**Not a pipeline stage.** `scripts/bench_throughput.py` is run by hand, like the labeling
benchmark. A timing is not reproducible in the sense the pipeline means: the same inputs
give another number tomorrow. Its report states the machine, the state of the GPU before
the runs and the commit, and is committed as a measurement, not rebuilt by `dvc repro`.

**One process per run, one configuration file, nothing reused.** `configs/bench.yaml`
lists the runs as a ladder in which each rung differs from the one above by what its
description says, starting from full precision in small batches and passing through the
setting the pipeline uses; runs that check the method and are not rungs are marked as
controls. Each run is its own process that builds everything fresh: its compiled code goes
to empty local caches with remote ones switched off, and a model file or an engine is
exported and built again, so no run inherits anything and a set-up time does not depend on
what ran before. A run is measured into a staging directory, by one writer at a time, and
swapped into place when complete, timings and embeddings together.

**A stored result is checked, not trusted.** It carries the settings, the digest of the
stream and the encoder it was measured with, and a fingerprint of where it came from: the
commit, the machine, the total size of the image files and the lock of its environment. A
series is continued only with results whose fingerprint is the present one, measured from
committed code. The report derives the stream from the data roles as they are now and
refuses a result of other settings, another stream or another encoder, a store that holds
other images than its result names, and a table that would mix two machines, two sets of
files or two locks of one environment. Results of different commits may stand together;
the report then names the commit of each run.

**The same stream for every run, every batch full, read once beforehand.** 30,720 images:
the 10,000 `dev` images, so that labels can be compared on images whose ground truth may be
read, filled up from the training pool. The count is a multiple of every batch size. A
short last batch is a second input shape, and a backend that specialises on shapes would
pay for it inside the timed part of some runs and not of others. Every run reads all files
once before it times anything, so the first run does not pay alone for a cold disk. The
files are then normally served from memory, but nothing pins them there. The `test` role
is never read.

**A timed window that opens on a store-file boundary, after the stock.** The first two
store files of a pass, 10,240 images, are not timed. That is more than any run's workers
hold prepared, so the window does not open on batches made before anything consumed them;
and because it opens and closes between two files, it holds the writes of exactly the
images it counts, the same 20,480 for every run. Start-up is reported separately. This
removes the stock a pass starts with, not the stock as such: a loader slightly slower than
the model can still live on its prepared batches for a while. So the report also gives the
rate of the first and of the second half of each window, and the loader is measured alone.

**Two kinds of passes, in turn.** Three passes run the loop as the pipeline runs it; their
median, with the lowest and the highest, is the rate of the run. Three more wait for the
device at the end of every stage: waiting for data, copying to the GPU, the model, copying
back, and writing store files with the pipeline's own writer. The clock is then read after
`torch.cuda.synchronize()`, so queued work is charged to the stage that queued it, and the
stage times must add up to the window. Both kinds embed every image and write the same
store; they differ in those waits alone. The two kinds alternate and each repeat starts
with the other kind, so that a run that slows down as it goes does not put one kind
systematically later. The report gives the rate of both; the difference between them is
an observation of three passes each, not a measurement of what the waits cost.

**Each side alone, described as what it is.** One prepared batch is fed through the loop
repeatedly (copies, forward pass, normalising, no image and no write), and the loader is
drained with no model behind it, at the batch size and worker count of each run, three
times. Its workers deliver in rounds of one batch each, so its window covers a whole
number of rounds: every worker contributes equally many batches. With many workers and
large batches that window is short. These are two further measurements to hold a run
against, each with its own variation, not hard ceilings and not sustained capacities.

**Output compared with the first run, image by image.** Each run keeps the embeddings of
its first pass. The report gives the cosine similarity to the baseline's embeddings per
image, and labels the `dev` images from both with the frozen prompts: how many labels
changed, in which direction, and the change in accuracy. A run passes if no label type
loses more than 0.5 points. The embeddings of later passes are compared with the first
pass of the same run, byte for byte, which shows whether a run repeats itself exactly.

**A second locked environment for other runtimes.** `envs/accel/` is a project of its own
with its own lock: this package plus ONNX, ONNX Runtime and TensorRT. Every package of the
main lock is pinned there to the main lock's version (`scripts/pin_accel_env.py` writes the
pins and, as a pre-commit hook, checks them), and tests compare the two locks, so the two
environments can differ only in the packages added. The module that uses those runtimes is
imported by nothing else; its tests live in a directory of their own, carry a marker, are
run with `uv run poe test-accel` and hold that module to the coverage floor there. One
control run starts the pipeline's setting in the second environment, so that a difference
between the environments themselves would be seen.

## Alternatives considered

- **A dependency group in the main project.** One lock is simpler, and the group would not
  even be installed by default. The lock file would still change, and with it the recorded
  input of every stage and the file the evaluation record names. Re-running the pipeline
  to confirm that nothing moved is possible, but re-embedding 100,000 images to add
  packages that no stage imports buys nothing.
- **Timing the extraction command itself.** It measures what is deployed, but its number
  mixes start-up, shard boundaries and resume logic, and it cannot say which part is slow.
  The benchmark uses the extraction's dataset class, loader settings, normalisation and
  shard writer, and its run with the pipeline's settings is compared with the store the
  pipeline wrote.
- **A profiler.** It answers where time goes inside the model. The question here is one
  level up, between loader, copies, model and disk, and the answer has to be a number that
  can be put next to the throughput.
- **Larger tolerance on the output, or none.** Without a stated limit "faster" would have
  no fixed meaning; the limit was set before any run was measured.

## Consequences

- The numbers are those of one machine in the state the report describes. The GPU of the
  development machine is shared with a desktop, and the report says how busy it was before
  the runs. The numbers that cost estimates are built on come from a run on a cloud GPU
  with nothing else on it.
- A window of 20,480 images is tens of batches at the large batch sizes. A loader that
  falls behind inside it shows as time in `wait_data` and as a slower second half. Nothing
  is run for hours, so nothing here establishes what a loader sustains for hours.
- The model files for the other runtimes are exported with weights and input in half
  precision, which is another precision policy than autocast, and those runs start in the
  second environment. A rung that changes the runtime therefore changes more than the
  runtime; the report says so and compares the output run by run.
- Every batch is full, and the files were read beforehand. The extraction ends each of its
  files on a shorter batch and may read from a cold or a remote disk; neither is in these
  numbers.
- Building everything fresh for every run makes a series slow to measure, and the set-up
  times are those of a first job: a deployment that keeps an engine or a compile cache
  pays less.
- Continuing a series needs committed code. During development a run is measured by name.
- Code under `src/dsm/bench` is part of the package, so the rehearsal records of ADR 7 are
  renewed when it changes. They compare against the same reports as before; nothing about
  the evaluated results changes.
- Two locks have to be kept in step. The tests fail when they are not, and one command
  restores it.
