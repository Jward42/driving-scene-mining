"""Wrap a pretrained open_clip model behind the two calls the pipeline needs.

The rest of the code depends on the small :class:`ImageEncoder` protocol, not on open_clip,
so the extraction loop can be tested with a stand-in encoder on a machine without a GPU.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any, Literal, Protocol

import numpy as np
import torch
from PIL import Image

from dsm.embed.spec import ModelSpec

Preprocess = Callable[[Image.Image], torch.Tensor]


class ImageEncoder(Protocol):
    """What the extraction loop needs from a model."""

    @property
    def dim(self) -> int: ...

    @property
    def preprocess(self) -> Preprocess: ...

    def encode_images(self, batch: torch.Tensor) -> np.ndarray:
        """Map a preprocessed batch to L2-normalised float32 rows."""
        ...


def l2_normalise(features: torch.Tensor) -> np.ndarray:
    """Normalise rows to unit length in float32, whatever precision they were computed in.

    Half-precision features are widened first: dividing in float16 leaves norms that are
    off by up to a few parts in ten thousand, a thousand times more than in float32.
    """
    wide = features.float()
    return (wide / wide.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32, copy=False)


class ModelLoadError(RuntimeError):
    """The library warned while building the model, so its outputs cannot be trusted."""


@contextmanager
def model_warnings_are_errors() -> Iterator[None]:
    """Turn what a model library reports about a model into an error.

    open_clip reports a doubtful combination of architecture and weights as a
    ``UserWarning`` and carries on. Deprecation notices of the libraries underneath are not
    about the model and stay warnings, so an unrelated upgrade cannot block a valid load.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        yield


def check_activation(spec: ModelSpec) -> None:
    """Refuse weights that were trained with another activation function than the config's.

    open_clip registers, for instance, the OpenAI weights under both ``ViT-L-14`` and
    ``ViT-L-14-quickgelu``. Only the second builds the network those weights were trained
    in; the first runs every layer with a slightly different activation and merely warns.
    Checked here from the library's own tables, before anything is downloaded.
    """
    import open_clip
    from open_clip.pretrained import get_pretrained_cfg

    config = open_clip.get_model_config(spec.name)
    tag = get_pretrained_cfg(spec.name, spec.pretrained)
    if config is None or not tag:
        raise ModelLoadError(f"open_clip does not list {spec.name} with {spec.pretrained}")
    built, trained = bool(config.get("quick_gelu", False)), bool(tag.get("quick_gelu", False))
    if built != trained:
        raise ModelLoadError(
            f"QuickGELU mismatch for {spec.model_id}: the weights were trained with "
            f"quick_gelu={trained}, the model config builds quick_gelu={built}"
        )


class OpenClipEncoder:
    """A pretrained image/text encoder pair loaded through open_clip."""

    def __init__(
        self,
        spec: ModelSpec,
        device: str = "cuda",
        precision: Literal["fp16", "fp32"] = "fp16",
    ) -> None:
        import open_clip  # deferred: importing it pulls in a large dependency tree

        self.spec = spec
        self.device = torch.device(device)
        self.precision = precision
        check_activation(spec)
        # Any other warning from the library while a model is assembled means the
        # architecture and the weights may not match. Such a model still runs and still
        # produces plausible embeddings, just not the ones the weights were trained to
        # produce, so the warning is the only signal there is.
        with model_warnings_are_errors():
            try:
                model, _, preprocess = open_clip.create_model_and_transforms(
                    spec.name,
                    pretrained=spec.pretrained,
                    image_resize_mode=spec.resize_mode,
                    device=self.device,
                )
            except Warning as warning:
                raise ModelLoadError(
                    f"open_clip warned while loading {spec.model_id}: {warning}"
                ) from warning
        self._model: Any = model.eval()
        self._preprocess: Preprocess = preprocess
        self._tokenizer: Any = open_clip.get_tokenizer(spec.name)
        with torch.no_grad():
            self._dim = int(self.encode_texts(["a photo"]).shape[1])

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def preprocess(self) -> Preprocess:
        return self._preprocess

    @property
    def preprocess_description(self) -> str:
        """The image transform pipeline as the library describes it, on one line.

        It names every step with its parameters (target size, interpolation, crop or pad,
        normalisation constants), so two runs with the same description fed the model the
        same pixels for the same file.
        """
        return " ".join(repr(self._preprocess).split())

    @property
    def logit_scale(self) -> float:
        """The multiplier the model was trained to apply to cosine similarities."""
        return float(self._model.logit_scale.exp().item())

    def _autocast(self) -> torch.autocast:
        enabled = self.precision == "fp16" and self.device.type == "cuda"
        return torch.autocast(self.device.type, dtype=torch.float16, enabled=enabled)

    @torch.no_grad()
    def encode_images(self, batch: torch.Tensor) -> np.ndarray:
        with self._autocast():
            features = self._model.encode_image(batch.to(self.device, non_blocking=True))
        return l2_normalise(features)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """One unit vector per text, each computed on its own.

        Encoding the texts as one batch is a little faster, but the result for a text then
        depends on which other texts share the batch (differences around 5e-4 per component
        in half precision). Two prompt sets that contain the same sentence would store
        slightly different vectors for it, and their scores would differ for a reason that
        has nothing to do with the prompts. There are at most a few hundred texts, so each
        one gets its own forward pass.
        """
        if not texts:
            raise ValueError("no text to encode")
        rows = []
        for text in texts:
            tokens = self._tokenizer([text]).to(self.device)
            with self._autocast():
                rows.append(self._model.encode_text(tokens))
        return l2_normalise(torch.cat(rows))
