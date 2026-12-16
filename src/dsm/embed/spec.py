"""Validated descriptions of an embedding run.

Everything that changes the numbers in an embedding lives in :class:`ModelSpec`, and the
store on disk is keyed by it. Two runs with the same spec may share a store; two runs with
different specs can never write into the same one.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

#: How a 1280x720 frame becomes the square input the model expects.
#:
#: - ``shortest``: scale the short side to the input size, then crop the centre square.
#:   Keeps proportions, discards the left and right 22% of a 16:9 frame each.
#: - ``squash``: scale both sides to the input size. Keeps the whole frame, distorts shapes.
#: - ``longest``: scale the long side to the input size and pad the rest. Keeps the whole
#:   frame and its proportions, spends 44% of the input on padding.
ResizeMode = Literal["shortest", "squash", "longest"]


#: Names end up in directory names: letters, digits, dot, underscore and single dashes only.
_SAFE = r"^[A-Za-z0-9._]+(-[A-Za-z0-9._]+)*$"


class ModelSpec(BaseModel):
    """One pretrained vision-language model and one way of feeding it images."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=_SAFE, description="open_clip architecture name")
    pretrained: str = Field(pattern=_SAFE, description="open_clip pretrained tag")
    resize_mode: ResizeMode

    @property
    def model_id(self) -> str:
        """Identifier written into every table derived from these embeddings."""
        return f"open_clip:{self.name}/{self.pretrained}@{self.resize_mode}"

    @property
    def text_model_id(self) -> str:
        """Identity of the text encoder, which does not depend on the resize mode."""
        return f"open_clip:{self.name}/{self.pretrained}"

    @property
    def text_slug(self) -> str:
        """Directory name for things that do not depend on image resizing (text embeddings)."""
        return f"{self.name}--{self.pretrained}"

    @property
    def slug(self) -> str:
        """Directory name of the image embeddings.

        Built by plain concatenation so that the pipeline definition (``dvc.yaml``), which
        can only substitute strings, arrives at the same path.
        """
        return f"{self.text_slug}--{self.resize_mode}"


class EmbedConfig(BaseModel):
    """How to run an extraction. None of these fields may change the embeddings beyond
    numerical noise; anything that does belongs in :class:`ModelSpec`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    encoder: ModelSpec
    precision: Literal["fp16", "fp32"] = "fp16"
    batch_size: int = Field(default=256, gt=0)
    workers: int = Field(default=16, ge=0)
    shard_size: int = Field(default=5000, gt=0)
