# Retrieval of rare scenes by text query

Encoder: `open_clip:ViT-L-14-quickgelu/openai@longest`. Query set: `q1`, 10 queries (SHA-256 of its definition: `76f19e7a943f2514`). Pools: `dev`, `probe_train`. The test role is not read.

Each query is a few sentences. They are embedded with the text encoder and averaged, and all images of a pool are ranked by cosine similarity with that average. The ranking is scored against a ground truth put together from the dataset's own labels: image attributes and the number of 2D boxes per category. Nothing is fitted: the sentences were written and committed before any score was computed, and no threshold or weight is chosen on labels.

- **Precision at k**: the share of the first k results that are relevant.
- **Recall at k**: the share of all relevant images of the pool that are among the first k results.
- **Lift at k**: precision at k divided by the share of relevant images in the pool. That share is the precision a random draw of k images has on average, so the lift says how many times more relevant images the query puts in front of a reviewer than random sampling does.

Images with equal scores have no order; where the cut after k results divides such a group, it counts with its share of relevant images, so a count can be a fraction. An image is left out of a query's pool when its labels do not answer the query: an attribute the query asks for is `undefined` and no other condition rules the image out.

Where a pool holds fewer than 20 relevant images for a query, only counts are given for it: no share, no rate and no range. A share computed from a handful of images moves by a large step with each of them.

## The queries

| query | relevant when | sentences |
| --- | --- | --- |
| `night_pedestrian` | timeofday is night; at least 1 box of person | “a dashcam photo of pedestrians on the street at night”<br>“a photo taken from a car at night with people walking”<br>“a night driving scene with a pedestrian crossing the road” |
| `night_rider` | timeofday is night; at least 1 box of rider | “a dashcam photo of a cyclist on the road at night”<br>“a photo taken from a car at night with a person riding a bicycle”<br>“a night driving scene with a motorcyclist ahead” |
| `rain_pedestrian` | weather is rainy; at least 1 box of person | “a dashcam photo of pedestrians in the rain”<br>“a photo taken from a car in rainy weather with people walking”<br>“a rainy street with pedestrians seen through a wet windshield” |
| `rain_rider` | weather is rainy; at least 1 box of rider | “a dashcam photo of a cyclist riding in the rain”<br>“a photo taken from a car in rainy weather with a person riding a bicycle”<br>“a rainy street with a motorcyclist seen through a wet windshield” |
| `snow_pedestrian` | weather is snowy; at least 1 box of person | “a dashcam photo of pedestrians on a snowy street”<br>“a photo taken from a car in snowy weather with people walking”<br>“a snow-covered road with a pedestrian crossing” |
| `highway_night_truck` | scene is highway; timeofday is night; at least 1 box of truck | “a dashcam photo of a truck on the highway at night”<br>“a photo taken from a car on a highway at night behind a truck”<br>“a night highway scene with a large truck ahead” |
| `train` | at least 1 box of train | “a dashcam photo of a train”<br>“a photo taken from a car of a train at a railroad crossing”<br>“a train on tracks beside the road” |
| `fog` | weather is foggy | “a dashcam photo of a road in dense fog”<br>“a photo taken from a car in foggy weather”<br>“a foggy road with low visibility” |
| `tunnel` | scene is tunnel | “a dashcam photo taken inside a tunnel”<br>“a photo taken from a car driving through a tunnel”<br>“the inside of a road tunnel” |
| `gas_station` | scene is gas stations | “a dashcam photo taken at a gas station”<br>“a photo taken from a car at a gas station with fuel pumps”<br>“a car stopped at a petrol station” |

![Share of relevant images in the pool and among the first 50 results](figures/retrieval.png)

Hollow: share of relevant images in the whole pool. Filled: precision of the first 50 results, with the central 95% of resampled pools. Rows with fewer than 20 relevant images in the pool carry their counts only. The axis is logarithmic; a precision of zero is drawn at its left end.

## Pool `dev`

### What the first results contain

| query | images scored | left out | relevant | share of pool % | relevant in first 10 | relevant in first 50 | relevant in first 100 | recall at 100 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `night_pedestrian` | 9,997 | 3 | 837 | 8.373 | 6 | 26 | 51 | 6.09 |
| `night_rider` | 10,000 | 0 | 108 | 1.080 | 6 | 8 | 12 | 11.11 |
| `rain_pedestrian` | 9,397 | 603 | 226 | 2.405 | 7 | 23 | 42 | 18.58 |
| `rain_rider` | 9,902 | 98 | 37 | 0.374 | 1 | 3 | 3 | 8.11 |
| `snow_pedestrian` | 9,397 | 603 | 298 | 3.171 | 8 | 28 | 55 | 18.46 |
| `highway_night_truck` | 9,995 | 5 | 131 | 1.311 | 5 | 13 | 22 | 16.79 |
| `train` | 10,000 | 0 | 14 | n/a | 1 | 1 | 2 | n/a |
| `fog` | 8,843 | 1,157 | 13 | n/a | 1 | 2 | 2 | n/a |
| `tunnel` | 9,947 | 53 | 27 | 0.271 | 8 | 21 | 24 | 88.89 |
| `gas_station` | 9,947 | 53 | 7 | n/a | 3 | 7 | 7 | n/a |

Fewer than 100 relevant images exist for `rain_rider` (37), `train` (14), `fog` (13), `tunnel` (27), `gas_station` (7): no ranking can fill the first 100 results with them.

### Precision and lift (with the central 95% of resampled pools)

| query | precision at 10 % | precision at 50 % | precision at 100 % | lift at 10 | lift at 50 | lift at 100 |
| --- | --- | --- | --- | --- | --- | --- |
| `night_pedestrian` | 60.0 (30.0 to 90.0) | 52.0 (38.0 to 66.0) | 51.0 (42.0 to 62.0) | 7.2 (3.5 to 10.9) | 6.2 (4.7 to 7.9) | 6.1 (5.0 to 7.4) |
| `night_rider` | 60.0 (10.0 to 80.0) | 16.0 (6.0 to 28.0) | 12.0 (6.0 to 19.0) | 55.6 (10.4 to 76.2) | 14.8 (6.0 to 25.5) | 11.1 (5.5 to 17.3) |
| `rain_pedestrian` | 70.0 (40.0 to 100.0) | 46.0 (34.0 to 62.0) | 42.0 (31.0 to 51.0) | 29.1 (16.1 to 40.3) | 19.1 (14.0 to 25.4) | 17.5 (13.4 to 21.1) |
| `rain_rider` | 10.0 (0.0 to 30.0) | 6.0 (0.0 to 14.0) | 3.0 (0.0 to 7.0) | 26.8 (0.0 to 73.3) | 16.1 (0.0 to 36.0) | 8.0 (0.0 to 19.3) |
| `snow_pedestrian` | 80.0 (50.0 to 100.0) | 56.0 (42.0 to 70.0) | 55.0 (45.0 to 65.0) | 25.2 (14.6 to 32.7) | 17.7 (13.5 to 22.3) | 17.3 (14.3 to 20.5) |
| `highway_night_truck` | 50.0 (20.0 to 80.0) | 26.0 (14.0 to 40.0) | 22.0 (15.0 to 32.0) | 38.1 (13.9 to 66.0) | 19.8 (11.1 to 30.1) | 16.8 (11.9 to 23.8) |
| `tunnel` | 80.0 (50.0 to 100.0) | 42.0 (26.0 to 58.0) | 24.0 (15.0 to 32.0) | 294.7 (175.5 to 447.6) | 154.7 (121.9 to 183.6) | 88.4 (73.5 to 99.5) |

Counts only, fewer than 20 relevant images in this pool: `train` (14), `fog` (13), `gas_station` (7).

### All queries together

A result counts once per query it was returned for, and an image relevant to two queries counts for both, among the results and in the random draws alike. The row counts pairs of query and result, not distinct images.

| first k per query | results looked at | relevant results | expected from random draws | ratio |
| --- | --- | --- | --- | --- |
| 10 | 100 | 46 | 1.7 | 26.5 |
| 50 | 500 | 132 | 8.7 | 15.2 |
| 100 | 1,000 | 220 | 17.3 | 12.7 |

## Pool `probe_train`

### What the first results contain

| query | images scored | left out | relevant | share of pool % | relevant in first 10 | relevant in first 50 | relevant in first 100 | recall at 100 % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `night_pedestrian` | 69,973 | 27 | 5,594 | 7.995 | 7 | 33 | 66 | 1.18 |
| `night_rider` | 69,998 | 2 | 743 | 1.061 | 2 | 16 | 28 | 3.77 |
| `rain_pedestrian` | 65,796 | 4,204 | 1,526 | 2.319 | 6 | 37 | 61 | 4.00 |
| `rain_rider` | 69,265 | 735 | 171 | 0.247 | 6 | 13 | 15 | 8.77 |
| `snow_pedestrian` | 65,796 | 4,204 | 2,032 | 3.088 | 7 | 32 | 67 | 3.30 |
| `highway_night_truck` | 69,975 | 25 | 927 | 1.325 | 6 | 25 | 39 | 4.21 |
| `train` | 70,000 | 0 | 105 | 0.150 | 2 | 5 | 9 | 8.57 |
| `fog` | 61,866 | 8,134 | 130 | 0.210 | 8 | 22 | 30 | 23.08 |
| `tunnel` | 69,634 | 366 | 129 | 0.185 | 9 | 37 | 63 | 48.84 |
| `gas_station` | 69,634 | 366 | 27 | 0.039 | 3 | 15 | 20 | 74.07 |

Fewer than 100 relevant images exist for `gas_station` (27): no ranking can fill the first 100 results with them.

### Precision and lift (with the central 95% of resampled pools)

| query | precision at 10 % | precision at 50 % | precision at 100 % | lift at 10 | lift at 50 | lift at 100 |
| --- | --- | --- | --- | --- | --- | --- |
| `night_pedestrian` | 70.0 (30.0 to 90.0) | 66.0 (52.0 to 80.0) | 66.0 (56.0 to 75.0) | 8.8 (3.8 to 11.5) | 8.3 (6.5 to 10.0) | 8.3 (7.0 to 9.4) |
| `night_rider` | 20.0 (0.0 to 60.0) | 32.0 (18.0 to 46.0) | 28.0 (19.0 to 37.0) | 18.8 (0.0 to 53.4) | 30.1 (17.4 to 43.3) | 26.4 (17.9 to 34.9) |
| `rain_pedestrian` | 60.0 (30.0 to 90.0) | 74.0 (60.0 to 84.0) | 61.0 (52.0 to 72.0) | 25.9 (12.8 to 38.1) | 31.9 (25.9 to 36.7) | 26.3 (22.5 to 31.2) |
| `rain_rider` | 60.0 (20.0 to 90.0) | 26.0 (12.0 to 40.0) | 15.0 (8.0 to 23.0) | 243.0 (81.9 to 374.4) | 105.3 (51.0 to 164.2) | 60.8 (32.2 to 93.0) |
| `snow_pedestrian` | 70.0 (40.0 to 100.0) | 64.0 (48.0 to 76.0) | 67.0 (56.0 to 75.0) | 22.7 (13.0 to 31.9) | 20.7 (15.7 to 24.8) | 21.7 (18.4 to 24.3) |
| `highway_night_truck` | 60.0 (20.0 to 90.0) | 50.0 (36.0 to 66.0) | 39.0 (30.0 to 49.0) | 45.3 (15.5 to 71.1) | 37.7 (27.6 to 49.4) | 29.4 (22.6 to 36.8) |
| `train` | 20.0 (0.0 to 50.0) | 10.0 (2.0 to 18.0) | 9.0 (3.0 to 15.0) | 133.3 (0.0 to 307.7) | 66.7 (14.3 to 123.5) | 60.0 (23.1 to 98.2) |
| `fog` | 80.0 (50.0 to 100.0) | 44.0 (32.0 to 62.0) | 30.0 (21.0 to 43.0) | 380.7 (237.9 to 515.5) | 209.4 (153.6 to 289.6) | 142.8 (105.4 to 190.7) |
| `tunnel` | 90.0 (70.0 to 100.0) | 74.0 (64.0 to 88.0) | 63.0 (53.0 to 72.0) | 485.8 (359.3 to 627.3) | 399.5 (341.2 to 502.9) | 340.1 (287.0 to 397.0) |
| `gas_station` | 30.0 (10.0 to 70.0) | 30.0 (18.0 to 42.0) | 20.0 (13.0 to 28.0) | 773.7 (232.1 to 1816.5) | 773.7 (501.3 to 1026.3) | 515.8 (379.8 to 644.8) |

### All queries together

A result counts once per query it was returned for, and an image relevant to two queries counts for both, among the results and in the random draws alike. The row counts pairs of query and result, not distinct images.

| first k per query | results looked at | relevant results | expected from random draws | ratio |
| --- | --- | --- | --- | --- |
| 10 | 100 | 56 | 1.7 | 33.7 |
| 50 | 500 | 235 | 8.3 | 28.3 |
| 100 | 1,000 | 398 | 16.6 | 23.9 |

### The same pool, smaller

Each query was also scored on 200 random parts of its pool, each with as many images as the query's pool in `dev`. Scores, labels and source are those of this pool; only the number of images changes. Cells give the relevant images among the first k: in the whole pool, then the mean over the parts and, in brackets, the nearest counts that were drawn around the central 95% of the parts. Queries with counts only in this pool are left out. The share of relevant images and the lift of each part were not computed.

| query | images per part | first 10: whole pool, parts | first 50: whole pool, parts | first 100: whole pool, parts |
| --- | --- | --- | --- | --- |
| `night_pedestrian` | 9,997 | 7, 6.7 (4 to 10) | 33, 27.5 (20 to 35) | 66, 48.3 (38 to 58) |
| `night_rider` | 10,000 | 2, 2.7 (0 to 5) | 16, 8.7 (4 to 14) | 28, 12.7 (7 to 19) |
| `rain_pedestrian` | 9,397 | 6, 6.7 (4 to 9) | 37, 24.0 (17 to 32) | 61, 42.6 (34 to 52) |
| `rain_rider` | 9,902 | 6, 1.8 (0 to 4) | 13, 3.2 (1 to 7) | 15, 4.5 (1 to 9) |
| `snow_pedestrian` | 9,397 | 7, 6.5 (3 to 9) | 32, 28.9 (22 to 35) | 67, 51.2 (42 to 60) |
| `highway_night_truck` | 9,995 | 6, 4.4 (2 to 7) | 25, 14.1 (9 to 20) | 39, 19.9 (14 to 27) |
| `train` | 10,000 | 2, 1.0 (0 to 3) | 5, 2.5 (0 to 6) | 9, 2.8 (0 to 7) |
| `fog` | 8,843 | 8, 3.9 (1 to 7) | 22, 5.5 (2 to 10) | 30, 6.4 (2 to 12) |
| `tunnel` | 9,947 | 9, 6.9 (4 to 10) | 37, 15.0 (9 to 22) | 63, 16.2 (9 to 25) |
| `gas_station` | 9,947 | 3, 2.4 (0 to 5) | 15, 3.4 (0 to 7) | 20, 3.4 (0 to 7) |

Queries with more relevant images among the first k of the whole pool than in the mean of its parts: 8 of 10 at k = 10, 10 of 10 at k = 50, 10 of 10 at k = 100.

Queries whose count in `dev` lies within that range of the parts: 9 of 10 at k = 10, 10 of 10 at k = 50, 10 of 10 at k = 100. `dev` holds other images, so this compares two pools of one size, not a pool with itself.

## What these numbers are and are not

- The first k results are a different fraction of pools of different size. What that did to the number of relevant images among them here is shown by the random parts of the larger pool; nothing beyond those counts was measured. Two different pools also differ in their images and in their shares of relevant images, so a difference between them is not an effect of size alone.
- The lift at k cannot exceed one over the share of relevant images, and falls short of it when fewer than k relevant images exist.
- The ground truth is the dataset's labels. A box of a pedestrian a few pixels high makes an image relevant whether or not a person or a model can see it, and an unlabeled pedestrian makes a correct result count as wrong. Attribute labels have their own disagreements, which the zero-shot report describes.
- The ranges after precision and lift are the central 95% of the values in 1,000 pools resampled image by image, each ranked and scored on its own. They show how much a number hangs on which images are in the pool. They are not checked confidence intervals for a fresh pool: a resample can repeat the top results it has but cannot contain an image that would rank above them, and at k = 10 one result moves the precision by 10 points. No range is given for the lift when a resampled pool held no relevant image. Other wordings of a query, other queries, and images from other cameras and places are not covered.
- The 10 queries were picked by hand among combinations the labels can express. Their mean is not an estimate for queries in general, so none is given.
- The comparison with random draws says how many more relevant results a reviewer sees in the same number of results. It is not a statement about cost. Random draws are the only baseline here; no other way of choosing images was tried.
- These are not final numbers: the single evaluation on the test role comes at the end of the stage, with this query set unchanged.

## Notes

- The queries were picked by hand with the label counts of both `dev` and the training pool on screen. The project's rule is to choose queries from `dev` counts only (docs/adr/0003); this departs from it. No model output was involved and the test role was not read. Every query has relevant images in `dev` (7 to 837).
- The sentences were committed before any score was computed and have not been changed; the digest of the query set in this report is that of the earlier commit.
