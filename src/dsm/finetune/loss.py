"""Focal loss: cross-entropy that gives less weight to examples already classified well."""

from __future__ import annotations

import torch
import torch.nn.functional as F

#: Target of an example whose label is not defined; it takes no part in the loss.
IGNORE = -1


def focal_loss(logits: torch.Tensor, target: torch.Tensor, *, gamma: float) -> torch.Tensor:
    """Mean of ``-(1 - p)^gamma * log(p)`` over the examples with a defined target.

    ``p`` is the probability the model gives the true class. With ``gamma = 0`` this is
    cross-entropy. With ``gamma > 0`` an example the model is already sure of contributes
    little, so the many easy images of the frequent classes do not drown the rare ones
    (Lin et al., 2017). A batch without any defined target gives a zero that still
    carries a gradient path, so the caller can add it to other terms.
    """
    if gamma < 0:
        raise ValueError("gamma must not be negative")
    keep = target != IGNORE
    if not bool(keep.any()):
        return logits.sum() * 0.0
    log_p = F.log_softmax(logits[keep].float(), dim=-1)
    log_true = log_p.gather(1, target[keep].unsqueeze(1)).squeeze(1)
    return (-((1 - log_true.exp()) ** gamma) * log_true).mean()
