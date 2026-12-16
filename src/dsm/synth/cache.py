"""Verified checkpoints shared by generation, checking, reporting and training.

Callers hold the directory lock for the duration of a write. A file alone never
counts as completed work. Each checkpoint is published after the data it names.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from dsm.synth import check, recipe

ROOT = Path("artifacts/synth/verified")
SOURCES = Path("data/raw/bdd100k/images/100k/train")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path: Path, record: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_table(path: Path, table: pa.Table) -> None:
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


def image_path(out: Path, key: str) -> Path:
    return out / "images" / f"{key}.jpg"


def prepare(
    out: Path,
    config: Path,
    jobs: list[recipe.Job],
    revisions: dict[str, str],
    sources: Path = SOURCES,
) -> dict[str, Any]:
    """Check identity before touching an existing plan, even on a partial run."""
    table = recipe.jobs_table(jobs)
    identity = {
        "config_sha256": sha(config),
        "plan_sha256": digest(table.to_pylist()),
        "sources_sha256": digest(
            {i: sha(sources / f"{i}.jpg") for i in {job.source_id for job in jobs}}
        ),
        "revisions": revisions,
    }
    path = out / "generation.json"
    jobs_path = out / "jobs.parquet"
    if path.exists():
        state = json.loads(path.read_bytes())
        if state.get("identity") != identity:
            raise ValueError("generation inputs changed or unverified legacy cache; use a new run")
    else:
        if any(p.name != "generation.json.tmp" for p in out.iterdir()):
            raise ValueError("unverified synthesis files; use an empty directory")
        state = {"identity": identity, "images": {}}
        write_json(path, state)
    if not jobs_path.exists() and not state["images"]:
        write_table(jobs_path, table)
    elif not pq.read_table(jobs_path).equals(table):
        raise ValueError("stored jobs differ from the generation plan")
    (out / "images").mkdir(exist_ok=True)
    return state


def finished(out: Path, state: dict[str, Any], key: str) -> bool:
    path = image_path(out, key)
    return path.is_file() and state["images"].get(key) == sha(path)


def generated(out: Path, config: Path) -> pa.Table:
    state = json.loads((out / "generation.json").read_bytes())
    identity = state.get("identity", {})
    if identity.get("config_sha256") != sha(config):
        raise ValueError("generation config changed or unverified legacy cache")
    jobs = pq.read_table(out / "jobs.parquet")
    if jobs.schema != recipe.JOBS_SCHEMA or digest(jobs.to_pylist()) != identity["plan_sha256"]:
        raise ValueError("unverified generation plan")
    keys = jobs["synth_id"].to_pylist()
    if set(keys) != set(state["images"]) or not all(finished(out, state, k) for k in keys):
        raise ValueError("missing or changed generated images; resume generation first")
    return jobs


def checker(out: Path, model: str, revision: str) -> dict[str, str]:
    return {
        "generation_sha256": sha(out / "generation.json"),
        "model": model,
        "revision": revision,
        "question_sha256": hashlib.sha256(check.question().encode()).hexdigest(),
    }


def read_replies(
    out: Path, identity: dict[str, str], keys: set[str], *, resume: bool = False
) -> dict[str, str]:
    """Every line binds one answer to the complete input and checker identity."""
    path = out / "replies.jsonl"
    result: dict[str, str] = {}
    if path.exists():
        data = path.read_bytes()
        end = data.rfind(b"\n") + 1
        if end != len(data) and not resume:
            raise ValueError("incomplete reply log")
        for line in data[:end].splitlines():
            entry = json.loads(line)
            key, reply = entry["synth_id"], entry["reply"]
            if key not in keys or key in result or not isinstance(reply, str):
                raise ValueError("unexpected or duplicate synthetic reply")
            if entry.get("sha256") != digest([identity, key, reply]):
                raise ValueError("reply or checking inputs changed; use a new run")
            result[key] = reply
        # A newline commits a reply. Under the writer lock discard only an
        # interrupted last write, after verifying every complete line.
        if end != len(data):
            with path.open("r+b") as stream:
                stream.truncate(end)
    return result


def checked(out: Path, config: Path) -> tuple[pa.Table, pa.Table, dict[str, Any]]:
    """Verify the chain through the check table before reporting or training."""
    jobs = generated(out, config)
    record = json.loads((out / "check.json").read_bytes())
    identity = checker(out, record["model"], record["revision"])
    if any(record.get(k) != v for k, v in identity.items()):
        raise ValueError("checking inputs changed")
    replies = read_replies(out, identity, set(jobs["synth_id"].to_pylist()))
    if len(replies) != len(jobs):
        raise ValueError("missing synthetic replies")
    if record.get("replies_sha256") != sha(out / "replies.jsonl"):
        raise ValueError("reply log differs from the completed check")
    checks = check.checks_table(
        [check.judge(row["synth_id"], row, replies[row["synth_id"]]) for row in jobs.to_pylist()]
    )
    if not pq.read_table(out / "checks.parquet").equals(checks):
        raise ValueError("checks do not match the recorded replies")
    return jobs, checks, record


def verified_kept(out: Path, config: Path) -> pa.Table:
    jobs, checks, _ = checked(out, config)
    expected = jobs.filter(checks["kept"])
    if not pq.read_table(out / "kept.parquet").equals(expected):
        raise ValueError("kept frames differ from verified checks")
    return expected
