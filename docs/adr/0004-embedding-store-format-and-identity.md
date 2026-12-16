# 4. Embedding store: fixed shards, a completion record, and a recorded identity

Status: accepted (revised, see "Revision")

## Context

[ADR 1](0001-offline-batch-with-a-compute-once-embedding-store.md) decided that image
embeddings are computed once and reused. This record fixes what such a store looks like on
disk and what makes two runs "the same store".

The extraction job is the longest GPU job of the pipeline (100,000 images, later also run
once on a cloud instance), so it must survive being killed. Its output is read by
every later step, so a reader must be able to tell a finished store from a half-written or
altered one without trusting the writer.

## Decision

One directory per model, resize mode and data role:
`artifacts/embeddings/<model>--<pretrained tag>--<resize mode>/<role>/`.

| File | Written | Purpose |
| --- | --- | --- |
| `store.json` | first | identity of the store, see below |
| `shard-NNNNN.parquet` | one at a time, via temporary name and rename | `image_id` and a fixed-size `float32` list |
| `shard-NNNNN.record.json` | right after its shard | checksum of the shard as written, its index, and the checksum of the `store.json` it was written under |
| `complete.json` | after the last shard | SHA-256 of `store.json` and of every shard |
| `runs.jsonl` | one line once a run owns the store, one after `complete.json` | code version, library versions, GPU; timings in the second line |

A lock file next to the directory (`<role>.lock`) is held by the writer from before it
reads or writes `store.json` until after its second log line. A run that is refused, by
the lock or by the identity check, writes nothing; so does a run that fails earlier, while
loading the model or checking the image directory.

- **Shard membership is a pure function** of the sorted id list and the shard size. A
  restarted job recomputes the plan and encodes only the shards that are not done. No
  progress file is needed, and none can go stale.
- **Batches never cross a shard boundary.** How the images of a shard are grouped into
  batches depends only on the shard plan and the batch size, not on where a run started.
  On a GPU the batch size can change the last bits of a result, so this is what makes a
  resumed store identical to an uninterrupted one.
- **A shard is done only if it still is the file this store wrote**: it matches the
  checksum in its record, the record names this shard index and the current `store.json`,
  and the shard holds exactly the planned ids. Recomputed instead of adopted are therefore:
  a damaged shard; a shard replaced without its record; a shard copied in together with
  its record from a store with a different `store.json`; and every shard, if `store.json`
  itself is replaced. What this cannot tell apart is a shard and record copied from a
  store whose `store.json` is byte-identical, which by the identity rules below is a
  store of the same rows.
- **Rows are validated before they are written**: `float32`, expected shape, finite, L2 norm
  within 1e-5 of 1. Normalisation is done in `float32` even when the model ran in half
  precision.
- **Readers require `complete.json`** and compare `store.json` and each shard against it.
  A directory that holds shards but no `store.json` is refused rather than given the
  identity of whatever run comes next. The model
  comparison additionally requires that a store was produced by the model it is scored as
  and holds exactly the images of the role whose labels it is scored against.
- **Identity** (`store.json`) is: model id including resize mode, embedding dimension, number
  and digest of image ids, shard size, batch size, numeric precision, the versions of
  `torch`, `torchvision`, `open-clip-torch` and `pillow` (the libraries that decode,
  resample and compute), the preprocessing pipeline as the library describes it (every
  step with its parameters), and the source of the images: the checksum of the archive
  they were unpacked from, the digest of the unpacked tree, and the subdirectory that was
  read. The image directory has to lie inside the unpacked directory, which is checked
  against its extraction marker first. A run whose identity differs refuses to continue
  the store.
- **One writer at a time.** The writer holds an advisory lock from before the identity
  check until after the completion record; a second run on the same directory fails at
  once.
- **Model loading is strict.** A `UserWarning` or `RuntimeWarning` raised while the model is
  assembled is an error (deprecation notices of underlying libraries are not), and the
  activation function the weights were trained with is checked against the model config
  before anything is downloaded. The filter cannot tell whether such a warning is about
  the model, so an unrelated one stops the load as well. That is accepted: a stopped load
  costs a look at the message, a wrongly assembled model costs every number after it.
- **Text embeddings carry their model too.** The prompt-embedding file records the text
  encoder that wrote it, and scoring refuses a file of another model: two models can share
  an embedding size, and the matrix product would go through without any error.

## Why identity and strict loading exist

The first comparison of candidate models was run with the OpenAI ViT-L/14 weights loaded
into open_clip's `ViT-L-14` config. That config uses the standard GELU activation; the
weights were trained with the "quick" approximation and belong to `ViT-L-14-quickgelu`. The
library printed one warning among the progress output and went on. The model produced
unit-length, finite, plausible embeddings and reasonable zero-shot scores, so no check on
the output could have caught it. The run was discarded and repeated; the measured
difference between the two builds is in [ADR 5](0005-image-encoder-chosen-on-dev.md).

What generalises from this: a wrongly assembled model is not detectable from the store, so
the store has to record what it was produced with, and the loader has to refuse to produce
anything when the library is unsure.

## Consequences

- Killing the job loses at most one shard (5,000 images by default). A test interrupts a
  run and checks that the resumed result is byte-identical to an uninterrupted one. On real
  data, a dev-role extraction was killed with SIGKILL after its first shard; the directory
  held that shard with its checksum record and no completion record, the next pipeline
  run wrote the one remaining shard, and both shards are byte-identical to those of an
  uninterrupted run of the same extraction.
- Upgrading `torch` or `open-clip-torch` makes existing stores read-only for the writer:
  a new extraction needs a new directory. That is deliberate. Mixing library versions inside
  one store would produce rows that are not comparable.
- The pipeline keeps finished stores across runs (`persist` in `dvc.yaml`). A change to
  the project's own extraction code that alters neither the recorded preprocessing
  pipeline nor any other identity field does not recompute them; the directory has to be
  removed by hand. Hashing the source files into the identity would close that gap at the
  price of recomputing every store after any edit, including a comment.
- The image-source check compares paths, types and sizes with the extraction marker. An
  image rewritten in place with the same size is not noticed.
- `runs.jsonl` changes on every invocation, so the directory hash changes even when no
  shard does. Downstream stages that depend on the directory then re-run; they are
  CPU-only and take seconds.
- The image id digest ties a store to one exact id list. Embedding a subset for a trial
  needs its own directory (the command names it `<role>-firstN`).

## Revision

The first version left ways to obtain a store that loads but holds the wrong rows. All
were confirmed against the code and closed:

- A shard counted as done if its ids matched. Replacing a finished shard with a
  same-shaped one and re-running made the run skip it and then issue a fresh completion
  record for it. Shards now carry a checksum record from the moment they are written.
- Identity did not cover the preprocessing pipeline or the source of the images.
- Two runs could initialise and fill the same directory at once (for example the same
  model in two precisions, which share a directory). There is now a writer lock.
- A directory with shards but without `store.json` was treated as new, and the
  completion record did not cover `store.json`.
- The text-embedding file recorded its model but nothing read it back.
- The comparison paired candidates by row count, not by image identity; text embeddings
  were not checked for NaN; the report stated its conditions (prompts per class,
  precision, machine) as fixed text instead of reading them from the records.
- Pipeline stages did not declare all the code and manifests their scripts read. A test
  now follows each script's absolute imports of project modules, transitively, and fails
  when a stage omits one of those files. A second test rules out what that walk does not
  follow: relative imports, and code in package `__init__.py` files.
- Every warning during model loading was escalated, which would have let an unrelated
  deprecation notice block a valid model.

One more thing surfaced while checking the fixes. The first
kill-and-resume drill on real data produced a second shard that was not byte-identical to
an uninterrupted run: 136 of its rows differed in the last bits (minimum cosine similarity
0.999986, largest element difference 7.9e-4). Those were exactly the images that had been
computed in a final batch of 136 where the uninterrupted run used full batches of 256. The
unit test had not caught it because its stand-in encoder computes each row independently
of the batch. Batches are now aligned to shards, the batch size is part of the identity,
and the drill was repeated with a byte-identical result.

A second look at the fixes found remaining gaps of the same kind, which were closed as
well: the shard record held only a checksum, so a shard copied in
together with its record, or a replaced `store.json`, was still adopted (records now name
the store identity and the shard index); the image directory was a separate argument from
the directory whose marker was verified (it now has to lie inside it, and the subdirectory
is part of the identity); the versions of the libraries that decode and resample images
were not recorded; the run log was written outside the lock; and the report attributed a
recorded rate to the GPU of a later run. What remains open is
listed under "Consequences".
