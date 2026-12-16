# Labeling speed on the CPU

Zero-shot labeling of the `probe_train` role (70,000 images) from stored embeddings (`open_clip:ViT-L-14-quickgelu/openai@longest`, 768 numbers per image) with prompt set `v5`: three label types with 6, 3, 6 classes.
The embeddings of the images and of the prompts already exist; no GPU is used, no label is read and no prediction is stored. Starting the process and importing the libraries is not timed.

CPU: AMD Ryzen 9 7950X3D 16-Core Processor, 32 logical cores; numpy 2.5.5. Each row is 5 repeats in one process; the table gives the median and, in brackets, the fastest and slowest repeat. The one-minute load average before the first run was 14.0, so other work on the machine may be included.

| BLAS threads | read embeddings (s) | read prompts (s) | score and pick (s) | total (s) | images/s, scoring only | images/s, total |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.545 (0.521 to 0.597) | 0.005 (0.005 to 0.006) | 0.0803 (0.0800 to 0.0819) | 0.632 (0.608 to 0.682) | 871,789 | 110,823 |
| library default | 0.535 (0.510 to 0.599) | 0.006 (0.006 to 0.006) | 0.0498 (0.0458 to 0.0543) | 0.591 (0.570 to 0.655) | 1,405,247 | 118,488 |

`read embeddings` includes checking every shard file against its recorded SHA-256 and decoding the Parquet files; whether the files were already in the operating system's cache was not controlled. `score and pick` is one matrix product per label type and taking the largest entry per image. Rates are computed from the medians. Within a row every repeat produced the same labels for every image; across the rows the labels are the same.

What this shows: once the embeddings of the images and of a prompt set exist, labeling this role takes the time in the `total` column on a CPU, most of it spent reading and verifying files. What it does not show: the cost of producing the image embeddings, which needs the GPU and is far larger; the cost of embedding a new prompt set, which needs the text encoder; writing the labels somewhere; and how this behaves for a store that does not fit in memory.
