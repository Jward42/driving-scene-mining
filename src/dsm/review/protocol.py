"""What a reviewer of label disagreements is asked, and the answers that can be given.

The reviewer sees an image and two labels of one label type, ``A`` and ``B``: the
dataset's and the model's, in an order drawn at random per item. Not knowing which is
which, the reviewer says which of them fits. The vocabulary lives in a config file that is
committed before any image is looked at; this module reads it and names the outcomes.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dsm.data.splits import ROLE_TO_OFFICIAL

#: The answers to "which label fits", which the code has to understand.
FITS: tuple[str, ...] = ("A", "B", "both", "neither", "unclear")

DATASET_ONLY = "dataset_only"  # the reviewer found that only the dataset's label fits
MODEL_ONLY = "model_only"  # the reviewer found that only the model's label fits
BOTH_FIT = "both_fit"
NEITHER_FITS = "neither_fits"
UNCLEAR = "unclear"
#: What an answer means once it is known which label was whose. These are judgements of
#: one reviewer, which is why none of them is called "wrong".
OUTCOMES: tuple[str, ...] = (DATASET_ONLY, MODEL_ONLY, BOTH_FIT, NEITHER_FITS, UNCLEAR)

#: The cause that has to come with a condition; the answer, to the second or the third
#: question, that has to come with a note.
QUALITY, OTHER = "quality", "other"


class SampleSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    per_label_type: int = Field(ge=1)
    min_per_stratum: int = Field(ge=0)
    seed: int = Field(ge=0)


class Protocol(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str
    sample: SampleSettings
    #: answer -> what it means, for the three questions
    fits: dict[str, str]
    causes: dict[str, str]
    conditions: dict[str, str]

    @field_validator("fits")
    @classmethod
    def _the_answers_the_code_knows(cls, fits: dict[str, str]) -> dict[str, str]:
        if tuple(fits) != FITS:
            raise ValueError(f"the answers to 'which label fits' are {FITS}, in that order")
        return fits

    @model_validator(mode="after")
    def _usable_vocabulary(self) -> Protocol:
        for name in (QUALITY, OTHER):
            if name not in self.causes:
                raise ValueError(f"causes need {name!r}")
        if not self.conditions:
            raise ValueError("the cause 'quality' needs conditions to name")
        if self.role not in ROLE_TO_OFFICIAL:
            raise ValueError(f"roles are {tuple(ROLE_TO_OFFICIAL)}, not {self.role!r}")
        for words in (self.fits, self.causes, self.conditions):
            for word, meaning in words.items():
                # Answers are typed into a sheet and several conditions are joined by ";".
                if not word or word != word.strip() or ";" in word or "," in word:
                    raise ValueError(f"not usable as an answer: {word!r}")
                if not meaning.strip():
                    raise ValueError(f"{word!r} has no definition")
        if len({w.lower() for w in self.causes}) != len(self.causes) or len(
            {w.lower() for w in self.conditions}
        ) != len(self.conditions):
            raise ValueError("answers must differ in more than their case")
        return self


def load(path: Path) -> Protocol:
    return Protocol.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def digest(path: Path) -> str:
    """SHA-256 of the config file as it is, comments included."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def outcome(fits: str, a_is_truth: bool) -> str:
    """What the reviewer's answer says, given which of the two labels was the dataset's."""
    if fits in ("A", "B"):
        return DATASET_ONLY if (fits == "A") == a_is_truth else MODEL_ONLY
    return {"both": BOTH_FIT, "neither": NEITHER_FITS, "unclear": UNCLEAR}[fits]
