import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

from dsm import runinfo, tracking


def test_run_info_is_serialisable_and_names_the_code_version(tmp_path: Path) -> None:
    lock = tmp_path / "uv.lock"
    lock.write_text("pinned")
    info = runinfo.collect(lock)
    json.dumps(info)  # must be plain data
    assert info["lock_sha256"] == hashlib.sha256(b"pinned").hexdigest()
    assert set(info["packages"]) == set(runinfo.PACKAGES)
    assert info["packages"]["numpy"] is not None
    # Inside the repository's working tree a commit is known; dirty is a boolean.
    assert info["git_commit"] is None or len(info["git_commit"]) == 40
    assert info["git_dirty"] in (True, False, None)


def test_run_info_records_nothing_personal(tmp_path: Path) -> None:
    text = json.dumps(runinfo.collect(tmp_path / "missing.lock"))
    assert str(Path.home()) not in text
    assert Path.home().name not in text
    assert runinfo.collect(tmp_path / "missing.lock")["lock_sha256"] is None


def test_run_info_survives_a_missing_git(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_git(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(runinfo.subprocess, "run", no_git)
    info = runinfo.collect()
    assert info["git_commit"] is None and info["git_dirty"] is None


def test_flatten_makes_dotted_keys() -> None:
    assert tracking.flatten({"a": 1, "encoder": {"name": "m", "opts": {"x": None}}}) == {
        "a": 1,
        "encoder.name": "m",
        "encoder.opts.x": None,
    }


def test_run_is_recorded_in_a_local_sqlite_file(tmp_path: Path) -> None:
    with tracking.run(
        "unit-test", "one", {"encoder": {"name": "m"}}, tmp_path / "mlruns"
    ) as mlflow:
        mlflow.log_metric("images_per_second", 123.0)
    database = tmp_path / "mlruns" / "mlflow.db"
    assert database.is_file()
    with sqlite3.connect(database) as con:
        assert con.execute("SELECT key, value FROM params").fetchall() == [("encoder.name", "m")]
        assert con.execute("SELECT key, value FROM metrics").fetchall() == [
            ("images_per_second", 123.0)
        ]
