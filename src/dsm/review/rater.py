"""A model as a second reviewer: what it is asked and how its answer is checked.

The model gets what the person got and nothing more: the captioned picture of an item, the
vocabulary of the protocol with its definitions, and the classes of the label type. Its
answer has to follow the rules of the person's sheet, and it has to give back the item
number that is printed in the picture and absent from the prompt. That shows the caption
of the picture was read; it does not show that the frame under the caption is the right
one, which rests on the sample's own check of its pictures.

Nothing here calls a model: ``scripts/model_review.py`` does, and stores every answer and
a record of the run next to the sheet it writes. That record is how a sheet is known to be
a model's (``load_run``).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dsm.review.protocol import OTHER, QUALITY, Protocol

#: The model's word for "no cause", which a person leaves as an empty cell: an empty
#: string is not accepted as an option of a structured answer.
NOT_GIVEN = "not_given"

#: The record of a run, next to the sheet the run wrote.
RUN_NAME = "run.json"
SHEET_NAME = "review.csv"

PROMPT = """\
You are reviewing one frame of a driving video for a study of label quality.

Open the image file `image.jpg` in the current directory and look at it. The white band at \
the top of the picture is a caption: the item number, the label type, and two labels, A and B. \
For this item the label type is `{label_type}`, label A is `{label_a}` and label B is `{label_b}`. \
The two labels come from two different sources; you are not told which, and it does not matter.

The classes a `{label_type}` label can be: {classes}.

Answer three questions about the image.

1. `fits`: which of the two labels describes this image? One of:
{fits}

2. `cause`: what in the image, if anything, makes the choice between A and B hard, or is \
typical of the label that does not fit? The main visible reason, one per item. This is a \
statement about the image, not about why either source chose its label. One of:
{causes}

3. `conditions`: visible conditions of the picture, whether or not they are the reason above. \
Any number of the following; an empty list means that none was observed:
{conditions}

Rules: if `fits` is `unclear`, `cause` may be `not_given`; otherwise give a cause. The cause \
`quality` needs at least one condition. `other`, as a cause or as a condition, needs a `note` \
that says what. If `fits` is `neither`, you may name the class that fits in `note`. Keep `note` \
short, in English, without commas or semicolons; leave it empty when there is nothing to add.

Also give `caption_item`: the item number printed at the start of the caption band of the \
image, as an integer. It is not stated in this text; read it from the picture.

Judge only from what is visible in this frame. Do not use any tool other than reading the image. \
Reply with the JSON object only.
"""


def _definitions(words: Mapping[str, str]) -> str:
    return "\n".join(
        f"   - `{word}`: {' '.join(meaning.split())}" for word, meaning in words.items()
    )


def prompt(
    label_type: str, label_a: str, label_b: str, protocol: Protocol, classes: Sequence[str]
) -> str:
    """The text one item is asked with. The item number is deliberately not part of it."""
    return PROMPT.format(
        label_type=label_type,
        label_a=label_a,
        label_b=label_b,
        classes=", ".join(classes),
        fits=_definitions(protocol.fits),
        causes=_definitions(protocol.causes),
        conditions=_definitions(protocol.conditions),
    )


def answer_schema(protocol: Protocol) -> dict[str, Any]:
    """JSON schema of an answer, for a tool that can hold a model to one."""
    return {
        "type": "object",
        "properties": {
            "fits": {"type": "string", "enum": list(protocol.fits)},
            "cause": {"type": "string", "enum": [*protocol.causes, NOT_GIVEN]},
            "conditions": {
                "type": "array",
                "items": {"type": "string", "enum": list(protocol.conditions)},
            },
            "note": {"type": "string"},
            "caption_item": {"type": "integer"},
        },
        "required": ["fits", "cause", "conditions", "note", "caption_item"],
        "additionalProperties": False,
    }


def extract(text: str) -> dict[str, Any]:
    """The JSON object in a reply that may wrap it in a code fence or a sentence."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    found = json.loads(text[start : end + 1])
    if not isinstance(found, dict):
        raise ValueError("the reply is not a JSON object")
    return found


def _cause(answer: Mapping[str, Any]) -> str:
    cause = answer.get("cause", "")
    return "" if cause == NOT_GIVEN or not isinstance(cause, str) else cause


def problems(answer: Mapping[str, Any], protocol: Protocol, number: int) -> list[str]:
    """Why an answer cannot go into a sheet: the rules of a person's row, and the picture.

    An answer that does not give back the item number printed in the picture did not read
    the caption of this picture, whatever else it says. Every field has to be there and of
    its type before the rules between the fields are applied: a missing note is not an
    empty note, and ``true`` is not the item number 1.
    """
    found = []
    caption = answer.get("caption_item")
    if type(caption) is not int or caption != number:
        found.append(f"read item {caption!r} from the picture, not {number}")
    fits = answer.get("fits")
    if not isinstance(fits, str) or fits not in protocol.fits:
        found.append(f"fits is {fits!r}")
    given = answer.get("cause")
    if not isinstance(given, str) or (given != NOT_GIVEN and given not in protocol.causes):
        found.append(f"cause is {given!r}")
    cause = _cause(answer)
    conditions = answer.get("conditions")
    if not isinstance(conditions, list) or any(
        not isinstance(c, str) or c not in protocol.conditions for c in conditions
    ):
        found.append(f"conditions are {conditions!r}")
        conditions = []
    if len(set(conditions)) != len(conditions):
        found.append("a condition is given twice")
    note = answer.get("note")
    if not isinstance(note, str):
        found.append(f"note is {note!r}, not a text")
        note = ""
    if fits != "unclear" and not cause:
        found.append("an answer other than 'unclear' needs a cause")
    if cause == QUALITY and not conditions:
        found.append("the cause 'quality' needs a condition")
    if (cause == OTHER or OTHER in conditions) and not _clean(note):
        found.append("'other' needs a note that says what")
    return found


def _clean(note: str) -> str:
    """A note as it goes into a cell: without the two characters read as separators."""
    return " ".join(note.replace(",", " ").replace(";", " ").split())


def sheet_cells(answer: Mapping[str, Any]) -> dict[str, str]:
    """An accepted answer as the reviewer's four cells of a sheet row.

    Conditions are joined the way a person separates them; the note loses the two
    characters that would be read as separators.
    """
    return {
        "fits": str(answer["fits"]),
        "cause": _cause(answer),
        "conditions": ";".join(answer["conditions"]),
        "note": _clean(str(answer["note"])),
    }


def sheet_digest(directory: Path) -> str:
    return hashlib.sha256((directory / SHEET_NAME).read_bytes()).hexdigest()


def load_run(directory: Path, protocol_sha256: str) -> dict[str, Any] | None:
    """The record of the model run that wrote the sheet in ``directory``; None for a person's.

    Who answered a sheet is read from what lies next to it, not from what the caller says:
    a directory with a run record holds a model's sheet, one without holds a person's. The
    record has to be of this protocol and of this very sheet, so a record copied next to
    another sheet, or a sheet edited after the run, is an error.
    """
    path = directory / RUN_NAME
    if not path.is_file():
        return None
    run = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(run, dict) or not isinstance(run.get("model"), str) or not run["model"]:
        raise ValueError(f"{path} does not name a model")
    if run.get("protocol_sha256") != protocol_sha256:
        raise ValueError(f"{path}: the model was asked under another protocol")
    if run.get("sheet_sha256") != sheet_digest(directory):
        raise ValueError(f"{path} is not the record of the sheet next to it")
    return run
