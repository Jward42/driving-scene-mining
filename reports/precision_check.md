# Half precision against full precision

Model `open_clip:ViT-L-14-quickgelu/openai@longest`. The first 500 images of the `dev` role (in id order) were embedded twice on the same GPU, once with half-precision autocast and once in full precision. Cosine similarity is between the two embeddings of the same image; 1 means identical direction. One run.

| images | min | 1st percentile | median | mean | max |
| --- | --- | --- | --- | --- | --- |
| 500 | 0.999967 | 0.999982 | 0.999997 | 0.999995 | 0.999999 |

The five images that differ most:

| image_id | cosine |
| --- | --- |
| b2828509-682cd3b2 | 0.999967 |
| b251b746-00138418 | 0.999979 |
| b1cd1e94-26dd524f | 0.999979 |
| b1d8735d-eee9f184 | 0.999981 |
| b258d359-49a3ad31 | 0.999982 |
