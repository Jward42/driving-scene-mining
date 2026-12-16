# 1. Offline batch processing with a compute-once embedding store

Status: accepted

## Context

The pipeline labels, calibrates, triages and searches a fixed collection of driving
images. Only one step needs a GPU: turning each image into an embedding with a
vision-language model. Everything after that (comparing against text embeddings, fitting a
temperature, sweeping thresholds, ranking for retrieval) is linear algebra on those
embeddings and is repeated many times while prompts and thresholds are tuned.

The workload is data mining over an archive, not a request/response service. What matters is
images per second and cost per image, not the latency of a single image.

## Decision

Run the pipeline as offline batch jobs. Compute image embeddings exactly once per model,
write them to sharded Parquet files, and make every downstream step read from that store on
CPU. The embedding job is sharded and resumable: each completed shard is recorded, and a
restarted job skips finished shards.

## Consequences

- Changing a prompt or a threshold costs seconds on CPU and never touches the GPU.
- Changing the model means recomputing every embedding; the store is keyed by model id so
  two models can coexist.
- Because a killed job loses at most one shard, the job can run on preemptible cloud
  instances.
- There is no low-latency serving path. That is out of scope.
- The shard bookkeeping is extra state that needs its own tests (resume gives the same
  result as an uninterrupted run).
