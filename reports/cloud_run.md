# One batch run of the embedding job on a rented GPU machine

Written by hand from the logs and records of the run; the tables it points to are generated.
Everything here happened once and was not repeated.

## What ran

The embedding job of this repository ([`scripts/embed_job.py`](../scripts/embed_job.py)),
unchanged, from a container image built at commit `ff4a33b` and pulled by digest, on one
`g2-standard-8` machine (8 virtual CPUs, 32 GiB of memory, one NVIDIA L4) in `us-central1`,
created and removed with the Terraform configuration in [`infra/gcp`](../infra/gcp). The
machine was not logged in to: it read its tasks from its metadata, fetched the image archive
and the label tables from a private bucket, embedded the three data roles (100,000 images),
copied the stores back, ran a short throughput measurement, copied that back and turned
itself off. Afterwards everything was destroyed.

Embedding the `test` role reads its images, not its labels. No label of the `test` role
was read on the machine or in any comparison below.

## What came out

| | |
| --- | --- |
| Images embedded | 100,000 in 20 store files, every store complete ([record of the job](cloud/job.jsonl)) |
| Rate inside the embedding steps | 137 images per second (124 with the start of each process counted) |
| Against the stores of the local RTX 4090 | cosine similarity per image at least 0.999979 over all 100,000; of 28,755 `dev` labels with a defined ground truth, 9 differ ([comparison](cloud/embeddings.md)) |
| Cost of a million images, embedding steps only | 1.90 US dollars on demand; 1.14 at the spot price, which is a calculation, since no spot machine ran ([cost](cloud/cost.md)) |
| Cost of the whole run | 2.16 US dollars for machine and disk at list prices, of which 0.76 is the disk of the stopped machine waiting to be deleted (see *Clean-up*) |
| Throughput on the L4 | 43 images per second in full precision, 159 with half precision and batches of 256, 204 with `torch.compile`, 220 with a TensorRT engine ([measurement](cloud/throughput.md)) |

The embeddings of the two machines are not equal bit for bit, in no row and no file. That
is expected of two different GPUs; what matters is how far apart they are and whether it
changes anything downstream, which is what the comparison measures.

## The interruption that was not planned

The plan was to reset the machine by hand in the middle of the job and see it resume. The
job was interrupted before that, by something else.

| time (UTC) | what happened |
| --- | --- |
| 00:40:54 | machine created |
| 00:41:36 | first boot; Docker installed and the image pulled (2 min), then a probe: driver, container runtime, GPU visible in a container |
| 00:45:37 | attempt 1 of the job starts; unpacking 99 s, `dev` 127 s, `probe_train` 498 s |
| 00:51:03 | the distribution's automatic upgrade starts in the background and restarts the container runtime among other services |
| 00:57:54 | attempt 1 fails 13 s into the `test` role: `No CUDA GPUs are available`. The process that was running when the upgrade came kept its GPU; the next one did not get one |
| 01:00:19 | machine reset by hand. By then the job had already failed and the machine was idle |
| 01:01:12 | attempt 2: unpacking skipped, 16 store files of `dev` and `probe_train` found complete and skipped, the 4 of `test` written (178 s); stores copied to the bucket at 01:05:24 |
| 01:07:44 | third boot, with the upgrade services stopped and masked; the job finds all 20 store files complete; the throughput measurement runs until 02:13:59 |
| 02:15:25 | machine off |

What this shows: a job that failed between two roles was started again on the same disk and
went on behind the finished store files, and the record of the job shows the failed attempt
and the one that finished. What it does not show: an interruption in the middle of a role
(that was done on the local machine only, where a killed and resumed extraction gave store
files equal byte for byte to an uninterrupted one), and a resume on a new machine with the
old disk attached.

The cause is fixed in the start-up script: the upgrade services are stopped, masked and
checked before any work starts, and a container of the job's image has to find the GPU
before the job is started.

## Capacity

The quota for one L4 had been granted. On the day, a spot machine could not be created in
any of the three zones of the region that were tried, and an on-demand one not in two of
them; each time the answer was that the zone had no such machine to give at the moment. A
first on-demand machine in the third zone was lost when it was stopped between two steps:
it could not be started again for the same reason. The machine of this run was found by a
loop over 13 zones, in a zone of the same region that had had none minutes earlier, and
was not stopped again until it was done. That is why this run is on demand, and why every
spot figure is a calculation.

## Clean-up

`terraform destroy` removed all ten resources. Listed afterwards by type, the project
held no instance, disk, snapshot, custom image, address, router, instance template,
bucket, image repository, service account or role binding of this run. What it still holds
was there before: the default network with its firewall rules and the default service
account.

Two things did not go as they should have:

- **The deletion was late.** The machine turned itself off at 02:15 as designed, and the
  destroy ran at 23:58, because the work was interrupted in between.
  A stopped machine costs nothing for processors, memory and GPU, but its 150 GiB disk
  was billed for those hours: 0.76 US dollars at list price.
- **The bucket is still listed as soft-deleted.** A deleted bucket is kept by the provider
  for seven days and then removed; it cannot be listed into without
  restoring it. Its objects were deleted after the bucket's own retention had been set to
  zero, about half a minute earlier; whether that was early enough for all of them is not
  known. If it was not, up to 6 GiB are billed for seven days, about 0.03 US dollars. The
  Terraform configuration now creates the bucket without soft delete.

## Changed after the run, and not run in the cloud again

After the run, weaknesses were found in the start-up script and the configuration, and
they were changed: a machine that cannot read its metadata, has no task
or fails turns itself off (before, the first two cases left it running); a time limit turns
it off whatever it is doing; finished stores and the record of the job are copied out after
a failure too; every boot leaves its own status file; the machine can write only below
`output/` in the bucket. These changes are tested with stand-ins for every command
([`tests/test_startup_script.py`](../tests/test_startup_script.py)) and validated by
`terraform validate`. They were not exercised on a cloud machine: the run described here
used the script as it was before them.

## What the numbers are not

- The costs are list prices times measured time, not an invoice. Storage in the bucket and
  the image registry, the download of the results and the first machine, which existed
  for a few minutes, are not counted.
- One run, one machine type, one encoder, images of 1280 by 720 pixels read from a local
  SSD. A larger model, another resolution or images read over a network change the rate
  and with it the cost per image.
- The cost is of the embedding step. Decoding video into frames before it and everything
  that uses the embeddings after it are not part of it.
- The throughput on the L4 was measured with the image of commit `ff4a33b`, which does not
  have the check for an idle GPU; the utilisation it recorded before each run was 0%.
