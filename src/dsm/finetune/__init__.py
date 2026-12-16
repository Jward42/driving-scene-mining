"""Fine-tuning the image tower with low-rank adapters, the text side left as it is.

The classifier of a fine-tuned model is the one the zero-shot pipeline uses: the class
vectors of the frozen prompt set. A model before and after fine-tuning is therefore
scored by the same code on the same vectors, and any difference comes from the images'
embeddings alone.
"""
