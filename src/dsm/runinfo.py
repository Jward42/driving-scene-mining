"""Record what produced a result: code version, environment, hardware.

Written next to every artifact a run creates, so that a number in a report can be traced to
the exact code and library versions behind it. Nothing personal is recorded: no user name,
no host name, no paths outside the repository.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any

PACKAGES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "open-clip-torch",
    "pillow",
    "numpy",
    "pyarrow",
    "scikit-learn",
)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], capture_output=True, text=True, check=True, timeout=10
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out


#: A container image holds the code without its repository, so the build writes the commit
#: it was made from, and whether the tree had uncommitted changes ("0" or "1"), into these.
COMMIT_VARIABLE = "DSM_GIT_COMMIT"
DIRTY_VARIABLE = "DSM_GIT_DIRTY"


def code_version() -> tuple[str | None, bool | None, str | None]:
    """Commit, whether there were uncommitted changes, and who says so.

    A repository is asked first and believed alone: the variables of an image count only
    where there is no repository to ask, so they cannot dress up a working tree.
    """
    commit, status = _git("rev-parse", "HEAD"), _git("status", "--porcelain")
    if commit is not None and status is not None:
        return commit, bool(status), "repository"
    baked = os.environ.get(COMMIT_VARIABLE)
    if not baked:
        return None, None, None
    return baked, {"0": False, "1": True}.get(os.environ.get(DIRTY_VARIABLE, "")), "image"


def _version(package: str) -> str | None:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def collect(lock_file: Path = Path("uv.lock")) -> dict[str, Any]:
    """Return a JSON-serialisable description of the current code and environment."""
    commit, dirty, said_by = code_version()
    info: dict[str, Any] = {
        "utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "code_version_from": said_by,
        "lock_sha256": hashlib.sha256(lock_file.read_bytes()).hexdigest()
        if lock_file.is_file()
        else None,
        "python": platform.python_version(),
        "packages": {name: _version(name) for name in PACKAGES},
        "gpu": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            info["gpu"] = {
                "name": torch.cuda.get_device_name(0),
                "memory_mib": torch.cuda.get_device_properties(0).total_memory // (1 << 20),
                "cuda": torch.version.cuda,
            }
    except ImportError:
        pass
    return info
