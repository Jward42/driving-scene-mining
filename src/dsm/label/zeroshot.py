"""Zero-shot classification from stored embeddings. CPU only.

The model was trained so that an image and a sentence describing it have embeddings that
point in similar directions. To classify, each class is given a few sentences (prompts),
and an image is assigned to the class whose sentences it is most similar to. Nothing is
trained and no labeled image is needed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np

TextEncoder = Callable[[Sequence[str]], np.ndarray]


def ensemble(prompt_embeddings: np.ndarray) -> np.ndarray:
    """Combine the embeddings of one class's prompts into one unit vector.

    The prompts are averaged and the mean is scaled back to unit length. Averaging cancels
    part of the wording-specific noise of each sentence; what the sentences share, the
    class, remains.
    """
    if prompt_embeddings.ndim != 2 or len(prompt_embeddings) == 0:
        raise ValueError("expected a non-empty [n_prompts, dim] array")
    if not np.isfinite(prompt_embeddings).all():
        # A NaN would survive the zero-norm check below and then win or lose every argmax.
        raise ValueError("prompt embeddings contain NaN or infinity")
    mean = prompt_embeddings.astype(np.float64).mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm == 0:
        raise ValueError("prompt embeddings cancel out to the zero vector")
    return (mean / norm).astype(np.float32)


def class_matrix(
    prompts: Mapping[str, Sequence[str]], encode_texts: TextEncoder
) -> tuple[list[str], np.ndarray]:
    """Return ``(classes, matrix)`` with one ensembled unit row per class."""
    classes = list(prompts)
    rows = [ensemble(encode_texts(list(prompts[name]))) for name in classes]
    return classes, np.stack(rows)


def similarities(images: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """Cosine similarity of every image with every class: ``[n_images, n_classes]``."""
    return images @ classes.T


def predict(scores: np.ndarray) -> np.ndarray:
    """Index of the most similar class per image. Ties go to the lower index."""
    return scores.argmax(axis=1)


def probabilities(scores: np.ndarray, scale: float) -> np.ndarray:
    """Softmax over classes of ``scale * similarity``.

    ``scale`` plays the role of an inverse temperature. The value a model was trained with
    is only a starting point: it was fitted for matching images to captions, not for
    choosing among a handful of weather classes, which is why calibration refits it.
    """
    logits = scale * scores.astype(np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)
