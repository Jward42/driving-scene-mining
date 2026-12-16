"""The recipe of a synthesis run (configs/synth.yaml) and the list of frames it asks for.

A recipe names source images by their ground truth and the conditions to render them in.
The layout of a source is kept (its depth map and its edges steer the diffusion model);
weather and time of day come from the text prompt. :func:`plan` turns the recipes into
jobs, one per frame. The plan is a pure function of the configuration, the label table and
the ids it may draw from, so a run that stopped can be continued and a finished run can be
checked against its plan.

Which labels a frame carries is stated per recipe (``carries``). A frame carries a weather
or a time of day only if the prompt asked for one, and a scene only if the recipe says the
scene of its source survives; every other label of the frame is ``undefined`` and is not
trained on.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

import pyarrow as pa
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dsm.label.prompts import GROUND_TRUTH_VALUES, LABEL_TYPES, UNDEFINED, scoreable_classes

#: Label types a prompt can set. The scene is a property of the source image.
PROMPTED: tuple[str, ...] = ("weather", "timeofday")

JOBS_SCHEMA = pa.schema(
    [
        pa.field("synth_id", pa.string(), nullable=False),
        pa.field("recipe", pa.string(), nullable=False),
        pa.field("source_id", pa.string(), nullable=False),
        pa.field("weather", pa.string(), nullable=False),
        pa.field("timeofday", pa.string(), nullable=False),
        pa.field("scene", pa.string(), nullable=False),
        pa.field("prompt", pa.string(), nullable=False),
        pa.field("seed", pa.int64(), nullable=False),
    ]
)


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Target(_Strict):
    """The conditions one frame is rendered in; a missing one is left out of the prompt."""

    weather: str | None = None
    timeofday: str | None = None

    @model_validator(mode="after")
    def _known_classes(self) -> Self:
        for label_type in PROMPTED:
            value = getattr(self, label_type)
            if value is not None and value not in scoreable_classes(label_type):
                raise ValueError(f"{label_type}: {value!r} is not a class of the dataset")
        return self


class Recipe(_Strict):
    name: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    count: int = Field(gt=0)
    #: label type -> the ground-truth values a source image may have
    source: dict[str, list[str]]
    #: Used in turn, frame after frame.
    targets: list[Target] = Field(min_length=1)
    #: The label types a frame of this recipe is labeled with.
    carries: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        for label_type, values in self.source.items():
            if label_type not in LABEL_TYPES:
                raise ValueError(f"source: unknown label type {label_type!r}")
            unknown = sorted(set(values) - set(GROUND_TRUTH_VALUES[label_type]))
            if not values or unknown:
                raise ValueError(f"source/{label_type}: needs values of the dataset, got {values}")
        if len(set(self.carries)) != len(self.carries) or set(self.carries) - set(LABEL_TYPES):
            raise ValueError(f"carries must name label types, each once: {self.carries}")
        for label_type in PROMPTED:
            given = [getattr(target, label_type) is not None for target in self.targets]
            if label_type in self.carries and not all(given):
                raise ValueError(f"a frame cannot carry a {label_type} that no prompt asked for")
        if "scene" in self.carries and UNDEFINED in self.source.get("scene", [UNDEFINED]):
            raise ValueError("to carry the scene, the sources must be limited to defined scenes")
        return self


class ControlNet(_Strict):
    model: str
    scale: float = Field(gt=0)


class Canny(ControlNet):
    low: int = Field(ge=0, le=255)
    high: int = Field(ge=0, le=255)


class Config(_Strict):
    version: str = Field(pattern=r"^[a-z0-9]+$")
    seed: int
    width: int = Field(gt=0, multiple_of=8)
    height: int = Field(gt=0, multiple_of=8)
    base_model: str
    depth_model: str
    depth: ControlNet
    canny: Canny
    steps: int = Field(gt=0)
    guidance: float = Field(gt=0)
    #: ``{scene}`` is replaced by the phrase of the source's scene.
    template: str
    style: str
    negative_prompt: str
    #: label type -> class -> the words that stand for it in a prompt
    phrases: dict[str, dict[str, str]]
    recipes: list[Recipe] = Field(min_length=1)

    @field_validator("template")
    @classmethod
    def _one_slot(cls, template: str) -> str:
        if template.count("{scene}") != 1 or len(re.findall(r"[{}]", template)) != 2:
            raise ValueError("template must contain '{scene}' once and no other braces")
        return template

    @model_validator(mode="after")
    def _complete(self) -> Self:
        if set(self.phrases) != set(LABEL_TYPES):
            raise ValueError(f"phrases must cover exactly {LABEL_TYPES}")
        for label_type, phrases in self.phrases.items():
            # A source of any scene can be drawn, also one whose scene was not labeled.
            wanted = set(scoreable_classes(label_type)) | (
                {UNDEFINED} if label_type == "scene" else set()
            )
            if set(phrases) != wanted or any(not p.strip() for p in phrases.values()):
                raise ValueError(f"phrases/{label_type}: needs one phrase for each of {wanted}")
        names = [recipe.name for recipe in self.recipes]
        if len(set(names)) != len(names):
            raise ValueError("duplicate recipe names")
        return self

    @property
    def total(self) -> int:
        return sum(recipe.count for recipe in self.recipes)

    def prompt(self, scene: str, target: Target) -> str:
        parts = [self.template.format(scene=self.phrases["scene"][scene])]
        parts += [
            self.phrases[label_type][value]
            for label_type in PROMPTED
            if (value := getattr(target, label_type)) is not None
        ]
        return ", ".join([*parts, self.style])


def load(path: Path) -> Config:
    """Read a recipe file; like a prompt set, it must be named after its version."""
    config = Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if config.version not in path.stem.split("."):
        raise ValueError(f"{path} declares version {config.version!r}, not found in its name")
    return config


@dataclass(frozen=True)
class Job:
    """One frame to generate, with the labels it will carry."""

    synth_id: str
    recipe: str
    source_id: str
    weather: str
    timeofday: str
    scene: str
    prompt: str
    seed: int

    def labels(self) -> dict[str, str]:
        return {label_type: getattr(self, label_type) for label_type in LABEL_TYPES}


def _draw(*parts: object) -> int:
    text = ":".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def plan(
    config: Config, labels: Sequence[Mapping[str, str]], allowed: Collection[str]
) -> list[Job]:
    """The frames the recipes ask for, drawn only from sources whose id is in ``allowed``.

    ``labels`` are rows of an image-label table. Within a recipe the sources are taken in
    an order fixed by the seed; when a recipe asks for more frames than it has sources, the
    sources are used again with the next target and another noise seed.
    """
    jobs: list[Job] = []
    for recipe in config.recipes:
        eligible = sorted(
            (
                row
                for row in labels
                if row["image_id"] in allowed
                and all(row[label_type] in values for label_type, values in recipe.source.items())
            ),
            key=lambda row: (_draw(config.seed, recipe.name, row["image_id"]), row["image_id"]),
        )
        if not eligible:
            raise ValueError(f"recipe {recipe.name!r}: no source image matches")
        for k in range(recipe.count):
            # A source that is used again moves on by one target with every use.
            use, position = divmod(k, len(eligible))
            target = recipe.targets[(position + use) % len(recipe.targets)]
            source = eligible[position]
            carried = {
                "weather": target.weather,
                "timeofday": target.timeofday,
                "scene": source["scene"],
            }
            jobs.append(
                Job(
                    synth_id=f"{config.version}-{recipe.name}-{k:04d}",
                    recipe=recipe.name,
                    source_id=source["image_id"],
                    prompt=config.prompt(source["scene"], target),
                    seed=_draw(config.seed, recipe.name, k) % 2**31,
                    **{
                        label_type: (value if label_type in recipe.carries and value else UNDEFINED)
                        for label_type, value in carried.items()
                    },
                )
            )
    return jobs


def jobs_table(jobs: Sequence[Job]) -> pa.Table:
    return pa.Table.from_pylist([asdict(job) for job in jobs], schema=JOBS_SCHEMA)
