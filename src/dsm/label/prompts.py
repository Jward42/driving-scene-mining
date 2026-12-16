"""Versioned prompt sets for zero-shot labeling.

A prompt set is a YAML file under ``configs/prompts/``. For each label type it lists the
classes the model may answer with and, per class, one or more phrases. Every phrase is
inserted into every template; the resulting sentences are the prompts of that class.

The ``undefined`` value that the dataset uses for unlabeled images is not a class a model
can be asked for, so it never appears in a prompt set; images whose ground truth is
``undefined`` are left out of scoring and counted separately.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from dsm.contracts import BDD_SCENE, BDD_TIMEOFDAY, BDD_WEATHER

#: The value the dataset uses when an attribute was not labeled.
UNDEFINED = "undefined"
#: label type -> every value the ground truth may take, ``undefined`` included
GROUND_TRUTH_VALUES: dict[str, tuple[str, ...]] = {
    "weather": BDD_WEATHER,
    "timeofday": BDD_TIMEOFDAY,
    "scene": BDD_SCENE,
}
LABEL_TYPES: tuple[str, ...] = tuple(GROUND_TRUTH_VALUES)


def scoreable_classes(label_type: str) -> tuple[str, ...]:
    """The classes of a label type that a model can be scored on, in ground-truth order."""
    return tuple(v for v in GROUND_TRUTH_VALUES[label_type] if v != UNDEFINED)


class PromptSet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    #: One line on what this set changes against the one it started from.
    description: str = ""
    templates: list[str] = Field(min_length=1)
    label_types: dict[str, dict[str, list[str]]]

    @field_validator("templates")
    @classmethod
    def _one_slot(cls, templates: list[str]) -> list[str]:
        for template in templates:
            if template.count("{}") != 1:
                raise ValueError(f"template must contain exactly one '{{}}': {template!r}")
        if len(set(templates)) != len(templates):
            raise ValueError("duplicate templates")
        return templates

    @field_validator("label_types")
    @classmethod
    def _covers_the_dataset(
        cls, label_types: dict[str, dict[str, list[str]]]
    ) -> dict[str, dict[str, list[str]]]:
        if set(label_types) != set(LABEL_TYPES):
            raise ValueError(f"label types must be exactly {LABEL_TYPES}")
        for label_type, classes in label_types.items():
            expected = scoreable_classes(label_type)
            if set(classes) != set(expected):
                raise ValueError(f"{label_type}: classes must be exactly {expected}")
            for name, phrases in classes.items():
                if not phrases or any(not p.strip() for p in phrases):
                    raise ValueError(f"{label_type}/{name}: needs at least one non-empty phrase")
                if len(set(phrases)) != len(phrases):
                    raise ValueError(f"{label_type}/{name}: duplicate phrases")
        return label_types

    def prompts(self, label_type: str) -> dict[str, list[str]]:
        """class -> prompts, classes in ground-truth order."""
        classes = self.label_types[label_type]
        return {
            name: [t.format(phrase) for t in self.templates for phrase in classes[name]]
            for name in scoreable_classes(label_type)
        }


def load_prompt_set(path: Path) -> PromptSet:
    """Read a prompt set; the file must be named after the version it declares.

    Outputs are stored under the declared version, so a copied file that still carries the
    version of its source would otherwise overwrite the embeddings of that other set.
    """
    prompt_set = PromptSet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if prompt_set.version != path.stem:
        raise ValueError(f"{path} declares version {prompt_set.version!r}, expected {path.stem!r}")
    return prompt_set
