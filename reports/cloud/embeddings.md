# The embeddings of the rented machine against this machine's

Encoder `open_clip:ViT-L-14-quickgelu/openai@longest`. Both machines embedded the same images with the same code and weights. Cosine similarity is between the two embeddings of one image; 1 means the same direction. Each store was read once.

| role | images | rows equal in every number | store files equal byte for byte | cosine min | cosine 1st percentile | cosine median | largest difference in one number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dev | 10,000 | 0 | 0 of 2 | 0.999991 | 0.999997 | 0.999999 | 0.000965 |
| probe_train | 70,000 | 0 | 0 of 14 | 0.999979 | 0.999997 | 0.999999 | 0.001192 |
| test | 20,000 | 0 | 0 of 4 | 0.999990 | 0.999997 | 0.999999 | 0.000996 |

## Labels of the `dev` role

The frozen prompts (`v5`) label every image of the `dev` role from both sets of embeddings. An image counts as changed when the two labels differ. Images without a defined ground truth are left out. No other role was labelled for this comparison.

| label type | images scored | labels changed | changed to right | changed to wrong | accuracy here | accuracy from the rented machine |
| --- | --- | --- | --- | --- | --- | --- |
| weather | 8,843 | 4 | 2 | 1 | 0.7104 | 0.7105 |
| timeofday | 9,965 | 1 | 0 | 1 | 0.9151 | 0.9150 |
| scene | 9,947 | 4 | 3 | 0 | 0.7312 | 0.7315 |
