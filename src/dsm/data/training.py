"""Fit eligibility is separate from official membership and embedding coverage."""

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path

from dsm.data import splits

# SHA-256 of the training ID -> SHA-256 of the JPEG shared with a held-out role.
# Keep image names out of public records. The pipeline verifies this against all images.
EXCLUDED = {
    "dd180844a32d43f1a639e1285ec70808f838f4407a0644a44982dbebca91dc00": (
        "5c9d497621227e95e4eeedb14c83fd91e1277455193d752eb5cb2b9044cef186"
    ),
}


def eligible(image_id: str) -> bool:
    return hashlib.sha256(image_id.encode()).hexdigest() not in EXCLUDED


def verify_images(root: Path, roles: Mapping[str, Sequence[str]]) -> None:
    """Verify the exclusion list using JPEG bytes, without reading labels."""

    def digest(role: str, image_id: str) -> str:
        path = root / splits.ROLE_TO_OFFICIAL[role] / f"{image_id}.jpg"
        return hashlib.sha256(path.read_bytes()).hexdigest()

    held = {digest(role, i) for role in ("dev", "test") for i in roles[role]}
    found = {
        hashlib.sha256(i.encode()).hexdigest(): sha
        for i in roles["probe_train"]
        if (sha := digest("probe_train", i)) in held
    }
    if found != EXCLUDED:
        raise splits.SplitMismatchError(
            "cross-role JPEG duplicates differ from the pinned training exclusions"
        )
