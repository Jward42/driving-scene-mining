"""Text queries for rare scenes, and what counts as a hit for each.

A query is a few sentences describing a scene. Its ground truth is put together from the
labels the dataset ships: the image attributes (weather, time of day, scene) and the number
of 2D boxes per category. Only combinations that these labels can express get a query, so
that every result can be scored without anyone looking at images.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dsm.label.prompts import LABEL_TYPES, UNDEFINED, scoreable_classes
from dsm.schemas import BDD_BOX_CATEGORIES, box_count_column


class BoxRule(BaseModel):
    """Holds when the boxes of the listed categories together number at least ``min_count``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    any_of: list[str] = Field(min_length=1)
    min_count: int = Field(default=1, ge=1)

    @field_validator("any_of")
    @classmethod
    def _known_categories(cls, any_of: list[str]) -> list[str]:
        unknown = sorted(set(any_of) - set(BDD_BOX_CATEGORIES))
        if unknown:
            raise ValueError(f"not box categories of the dataset: {unknown}")
        if len(set(any_of)) != len(any_of):
            raise ValueError("duplicate categories")
        return any_of


class Query(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    #: The ground truth in words, for the report.
    description: str = Field(min_length=1)
    #: The sentences that are embedded; their embeddings are averaged.
    texts: list[str] = Field(min_length=1)
    #: label type -> accepted ground-truth values
    attributes: dict[str, list[str]] = {}
    #: every rule must hold
    boxes: list[BoxRule] = []

    @field_validator("texts")
    @classmethod
    def _distinct_texts(cls, texts: list[str]) -> list[str]:
        if any(not text.strip() or text != text.strip() for text in texts):
            raise ValueError("texts must be non-empty and without surrounding spaces")
        if len(set(texts)) != len(texts):
            raise ValueError("duplicate texts")
        return texts

    @field_validator("attributes")
    @classmethod
    def _known_values(cls, attributes: dict[str, list[str]]) -> dict[str, list[str]]:
        for label_type, accepted in attributes.items():
            if label_type not in LABEL_TYPES:
                raise ValueError(f"label types are {LABEL_TYPES}, not {label_type!r}")
            # `undefined` is the absence of a label, not a scene that can be asked for.
            unknown = sorted(set(accepted) - set(scoreable_classes(label_type)))
            if unknown or not accepted:
                raise ValueError(f"{label_type}: needs values of the dataset, got {accepted}")
            if len(set(accepted)) != len(accepted):
                raise ValueError(f"{label_type}: duplicate values")
        return attributes

    @model_validator(mode="after")
    def _has_a_ground_truth(self) -> Query:
        if not self.attributes and not self.boxes:
            raise ValueError(f"{self.id}: a query needs at least one condition to be scored")
        return self


class QuerySet(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(min_length=1)
    description: str = ""
    queries: list[Query] = Field(min_length=1)

    @field_validator("queries")
    @classmethod
    def _distinct_ids(cls, queries: list[Query]) -> list[Query]:
        ids = [query.id for query in queries]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate query ids")
        return queries


def load_query_set(path: Path) -> QuerySet:
    """Read a query set; the file must be named after the version it declares.

    Embeddings and results are stored under the declared version, so a copied file that
    still carries the version of its source would overwrite those of the other set.
    """
    query_set = QuerySet.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if query_set.version != path.stem:
        raise ValueError(f"{path} declares version {query_set.version!r}, expected {path.stem!r}")
    return query_set


def digest(query_set: QuerySet) -> str:
    """SHA-256 of everything a query set defines: version, sentences and conditions.

    Comments and layout of the file are not part of it. A set that has been scored is
    pinned by this value, so that a later edit under the same version name cannot pass for
    the set the reported numbers belong to.
    """
    canonical = json.dumps(query_set.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Truth:
    """The answer of the labels for every image of a table, in its row order."""

    relevant: np.ndarray  # the image matches the query
    known: np.ndarray  # the labels decide the question; ``relevant`` is False where not


def truth(query: Query, table: pa.Table) -> Truth:
    """Evaluate the conditions of ``query`` on an image-label table.

    A condition can be true, false or unknown; it is unknown when the attribute it asks for
    is ``undefined``. An image matches when every condition is true. It is ruled out when
    any condition is false, whatever the others say: an image without a pedestrian is not
    "rain with a pedestrian" even if its weather was never labeled. What remains, no false
    condition and at least one unknown, has no answer and must be left out of scoring.
    """
    n = table.num_rows
    any_false = np.zeros(n, dtype=bool)
    any_unknown = np.zeros(n, dtype=bool)
    for label_type, accepted in query.attributes.items():
        values = np.array(table[label_type].to_pylist(), dtype=object)
        undefined = values == UNDEFINED
        any_unknown |= undefined
        any_false |= ~undefined & ~np.isin(values, accepted)
    for rule in query.boxes:
        count = np.zeros(n, dtype=np.int64)
        for category in rule.any_of:
            count += table[box_count_column(category)].to_numpy(zero_copy_only=False)
        any_false |= count < rule.min_count
    return Truth(relevant=~any_false & ~any_unknown, known=any_false | ~any_unknown)
