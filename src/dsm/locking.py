"""Advisory file locks, so two runs of the same job cannot interleave their writes.

POSIX only (``fcntl``). The lock is advisory: it serialises cooperating processes that take
it, and does nothing against a program that writes the files without asking.
"""

from __future__ import annotations

import fcntl
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


class LockHeldError(RuntimeError):
    """Another process holds the lock."""


@contextmanager
def exclusive_lock(lock_path: Path) -> Iterator[None]:
    """Hold an exclusive lock on ``lock_path``; raise :class:`LockHeldError` if it is taken.

    The lock file is created if needed and left in place afterwards: removing it would let a
    third process lock a different file of the same name. The lock is released when the
    handle closes, which also happens if the process dies.
    """
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise LockHeldError(f"{lock_path} is held by another process") from exc
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)
