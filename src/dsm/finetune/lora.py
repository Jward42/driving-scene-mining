"""Low-rank adapters (LoRA) on the attention weights of a transformer tower.

For a frozen weight ``W`` the adapter learns two small matrices and uses
``W + (alpha / rank) * B @ A`` in its place. ``B`` starts at zero, so a model with fresh
adapters computes exactly what it computed before. Only the query and the value projection
of every attention layer are adapted, the choice of the original LoRA paper.

open_clip keeps the three projections of an attention layer in one matrix,
``in_proj_weight``, of shape ``[3 * dim, dim]``: queries, keys, values. The adapter is
attached as a parametrization of that matrix (``torch.nn.utils.parametrize``), which
leaves the layer's own code untouched and makes merging a library call: removing the
parametrization writes the adapted matrix back as an ordinary weight.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn
from torch.nn.utils import parametrize

ADAPTED = "in_proj_weight"


def image_tower(encoder: Any) -> nn.Module:
    """The image tower of an :class:`dsm.embed.encoder.OpenClipEncoder`.

    The encoder does not hand out its model, because nothing in the pipeline may change
    it. Fine-tuning is the one place that does, so the reach inside is made here, once.
    """
    tower = encoder._model.visual
    assert isinstance(tower, nn.Module)
    return tower


class LowRankUpdate(nn.Module):
    """Adds a low-rank update to the query rows and the value rows of a ``[3d, d]`` matrix."""

    def __init__(self, dim: int, rank: int, alpha: float, generator: torch.Generator) -> None:
        super().__init__()
        if rank < 1 or rank > dim:
            raise ValueError(f"rank must be between 1 and {dim}")
        self.dim = dim
        self.scale = alpha / rank
        bound = 1 / math.sqrt(dim)

        def down() -> nn.Parameter:
            return nn.Parameter(torch.empty(rank, dim).uniform_(-bound, bound, generator=generator))

        def up() -> nn.Parameter:
            return nn.Parameter(torch.zeros(dim, rank))

        self.query_a, self.query_b = down(), up()
        self.value_a, self.value_b = down(), up()

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        dim = self.dim
        query = weight[:dim] + self.scale * (self.query_b @ self.query_a)
        value = weight[2 * dim :] + self.scale * (self.value_b @ self.value_a)
        return torch.cat([query, weight[dim : 2 * dim], value])


def _layers(tower: nn.Module) -> Iterator[tuple[str, nn.Module]]:
    for name, module in tower.named_modules():
        if parametrize.is_parametrized(module, ADAPTED):
            yield name, module
            continue
        weight = getattr(module, ADAPTED, None)
        if isinstance(weight, nn.Parameter):
            yield name, module


def attach(tower: nn.Module, *, rank: int, alpha: float, seed: int) -> int:
    """Freeze ``tower`` and give every attention layer an adapter; return their number."""
    if any(parametrize.is_parametrized(module, ADAPTED) for _, module in _layers(tower)):
        raise ValueError("the tower already has adapters")
    tower.requires_grad_(False)
    generator = torch.Generator().manual_seed(seed)
    attached = 0
    for name, module in list(_layers(tower)):
        weight = getattr(module, ADAPTED)
        rows, dim = weight.shape
        if rows != 3 * dim:
            raise ValueError(f"{name}.{ADAPTED} has shape {tuple(weight.shape)}, not [3d, d]")
        update = LowRankUpdate(dim, rank, alpha, generator).to(weight.device)
        parametrize.register_parametrization(module, ADAPTED, update)
        attached += 1
    if attached == 0:
        raise ValueError(f"no layer of the tower has a parameter named {ADAPTED}")
    return attached


def _updates(tower: nn.Module) -> Iterator[tuple[str, LowRankUpdate]]:
    for name, module in _layers(tower):
        if parametrize.is_parametrized(module, ADAPTED):
            lists: Any = module.parametrizations
            update = lists[ADAPTED][0]
            assert isinstance(update, LowRankUpdate)
            yield name, update


def parameters(tower: nn.Module) -> list[nn.Parameter]:
    """The adapters' parameters: all that is trained."""
    return [p for _, update in _updates(tower) for p in update.parameters()]


def state(tower: nn.Module) -> dict[str, torch.Tensor]:
    """The adapters alone, by layer; a few megabytes where the tower has hundreds."""
    return {
        f"{name}.{key}": value.detach().cpu()
        for name, update in _updates(tower)
        for key, value in update.state_dict().items()
    }


def load(tower: nn.Module, saved: dict[str, torch.Tensor]) -> None:
    """Fill attached adapters from :func:`state`; the layers must match exactly."""
    updates = dict(_updates(tower))
    wanted = {f"{name}.{key}" for name, update in updates.items() for key in update.state_dict()}
    if set(saved) != wanted:
        raise ValueError("the saved adapters are not those of this tower")
    for name, update in updates.items():
        update.load_state_dict({key: saved[f"{name}.{key}"] for key in update.state_dict()})


def merge(tower: nn.Module) -> int:
    """Write every adapted matrix back as a plain weight; return the number of layers."""
    merged = 0
    for _, module in list(_layers(tower)):
        if parametrize.is_parametrized(module, ADAPTED):
            parametrize.remove_parametrizations(module, ADAPTED, leave_parametrized=True)
            merged += 1
    return merged
