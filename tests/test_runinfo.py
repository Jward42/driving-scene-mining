"""What a run records about the code it ran."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from pathlib import Path

import pytest

from dsm import runinfo


def answers(table: dict[tuple[str, ...], str]) -> Callable[..., str | None]:
    return lambda *args: table.get(args)


def test_a_repository_is_believed_and_the_variables_of_an_image_are_not_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(runinfo.COMMIT_VARIABLE, "from-the-image")
    monkeypatch.setenv(runinfo.DIRTY_VARIABLE, "0")
    git = {("rev-parse", "HEAD"): "abc123", ("status", "--porcelain"): " M file.py"}
    monkeypatch.setattr(runinfo, "_git", answers(git))
    assert runinfo.code_version() == ("abc123", True, "repository")
    git[("status", "--porcelain")] = ""
    assert runinfo.code_version() == ("abc123", False, "repository")


@pytest.mark.parametrize(
    ("dirty", "expected"), [("0", False), ("1", True), ("", None), ("yes", None), (None, None)]
)
def test_without_a_repository_the_image_says_what_it_was_built_from(
    monkeypatch: pytest.MonkeyPatch, dirty: str | None, expected: bool | None
) -> None:
    monkeypatch.setattr(runinfo, "_git", answers({}))
    monkeypatch.setenv(runinfo.COMMIT_VARIABLE, "abc123")
    if dirty is None:
        monkeypatch.delenv(runinfo.DIRTY_VARIABLE, raising=False)
    else:
        monkeypatch.setenv(runinfo.DIRTY_VARIABLE, dirty)
    assert runinfo.code_version() == ("abc123", expected, "image")


def test_neither_a_repository_nor_an_image_leaves_the_code_unnamed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(runinfo, "_git", answers({}))
    monkeypatch.delenv(runinfo.COMMIT_VARIABLE, raising=False)
    monkeypatch.setenv(runinfo.DIRTY_VARIABLE, "0")  # a state without a commit names nothing
    assert runinfo.code_version() == (None, None, None)
    info = runinfo.collect(lock_file=tmp_path / "no.lock")
    assert (info["git_commit"], info["git_dirty"], info["code_version_from"]) == (None, None, None)
    assert info["lock_sha256"] is None


def test_collect_names_the_lock_and_the_packages(tmp_path: Path) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_bytes(b"locked")
    info = runinfo.collect(lock_file=lock)
    assert info["lock_sha256"] == hashlib.sha256(b"locked").hexdigest()
    assert set(info["packages"]) == set(runinfo.PACKAGES)
    assert info["code_version_from"] in {"repository", None}


def test_git_that_cannot_be_run_answers_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(runinfo.subprocess, "run", broken)
    assert runinfo._git("rev-parse", "HEAD") is None
