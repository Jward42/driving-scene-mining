"""A validation fold inside the training pool, for work that trains more than a probe.

Fine-tuning needs images it can watch its loss on while it trains. ``dev`` cannot serve:
everything tuned so far was tuned on it, and it stays the place where a trained model is
compared with the frozen pipeline. The fold is therefore cut out of ``probe_train``.

Exclude cross-role duplicates before assigning folds. An eligible image belongs to the
fold when a hash of its id and a seed falls into one residue class,
so the assignment needs no stored list and does not change when other images come or go.
The committed record (``splits/lora_folds.json``) holds the seed, the two counts and the
two checksums; :func:`split` refuses ids that do not reproduce it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

from dsm.data import training
from dsm.data.splits import SplitMismatchError, checksum

DEFAULT_RECORD_PATH = Path("splits/lora_folds.json")
ROLE = "probe_train"
FOLDS: tuple[str, ...] = ("fit", "val")


def in_validation(image_id: str, *, seed: int, parts: int) -> bool:
    """Whether the image falls into the validation fold: one image in ``parts``."""
    if parts < 2:
        raise ValueError("parts must be at least 2")
    digest = hashlib.sha256(f"{seed}:{image_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % parts == 0


def assign(ids: Sequence[str], *, seed: int, parts: int) -> dict[str, list[str]]:
    """fold -> its sorted ids."""
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate image ids")
    folds: dict[str, list[str]] = {name: [] for name in FOLDS}
    for image_id in sorted(ids):
        if not training.eligible(image_id):
            continue
        folds["val" if in_validation(image_id, seed=seed, parts=parts) else "fit"].append(image_id)
    return folds


def build_record(ids: Sequence[str], *, seed: int, parts: int) -> dict[str, object]:
    folds = assign(ids, seed=seed, parts=parts)
    return {
        "role": ROLE,
        "seed": seed,
        "parts": parts,
        "excluded": len(ids) - sum(map(len, folds.values())),
        "folds": {
            name: {"count": len(members), "sha256": checksum(members)}
            for name, members in folds.items()
        },
    }


def split(ids: Sequence[str], record_path: Path = DEFAULT_RECORD_PATH) -> dict[str, list[str]]:
    """The two folds of ``ids``, which must be the ids the committed record was made from."""
    record = json.loads(record_path.read_text(encoding="utf-8"))
    seed, parts = int(record["seed"]), int(record["parts"])
    if build_record(ids, seed=seed, parts=parts) != record:
        raise SplitMismatchError(f"the folds of these ids are not the ones in {record_path}")
    return assign(ids, seed=seed, parts=parts)
