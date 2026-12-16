"""Ways of running the image tower: PyTorch as the pipeline runs it, optionally compiled.

Every backend takes the float32 pixels the preprocessing produced, already on the device,
and returns the features before normalisation, on the device. What happens in between
(casting to half precision, a compiled graph, another runtime) is the backend's business
and is charged to the ``model`` stage.

The tower is read from an :class:`~dsm.embed.encoder.OpenClipEncoder`, so every backend
starts from the weights and the strict loading the pipeline uses. ``visual(pixels)`` is
what ``encode_image`` of the library calls before normalising.
"""

from __future__ import annotations

from typing import Any, Literal, cast

import torch

from dsm.embed.encoder import OpenClipEncoder


def image_tower(encoder: OpenClipEncoder) -> torch.nn.Module:
    # The encoder module is an input of the embedding stages of the pipeline; reaching
    # into it here keeps that file, and with it those stages, unchanged.
    return cast(torch.nn.Module, encoder._model.visual)


def input_size(tower: torch.nn.Module) -> tuple[int, int]:
    size: Any = tower.image_size
    return (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))


class TorchBackend:
    """The tower in PyTorch, under half-precision autocast or in full precision."""

    def __init__(
        self,
        tower: torch.nn.Module,
        precision: Literal["fp16", "fp32"],
        compile_mode: str | None = None,
    ) -> None:
        self._half = precision == "fp16"
        tower = tower.eval()
        self._forward: Any = (
            tower if compile_mode is None else torch.compile(tower, mode=compile_mode)
        )

    @torch.no_grad()
    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        enabled = self._half and pixels.device.type == "cuda"
        with torch.autocast(pixels.device.type, dtype=torch.float16, enabled=enabled):
            return cast(torch.Tensor, self._forward(pixels))


def release(encoder: OpenClipEncoder) -> None:
    """Take the PyTorch model off the device once another runtime holds its own copy.

    Otherwise the memory in use during a run of that runtime would be the runtime's and
    PyTorch's together, which is not what a deployment of the runtime would hold.
    """
    encoder._model.to("cpu")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
