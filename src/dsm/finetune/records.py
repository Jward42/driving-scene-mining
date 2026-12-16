"""Bind LoRA results to the verified inputs and claim a test read before it happens."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from dsm.data import splits

MODELS = Path("artifacts/lora/verified")
PURPOSE = "LoRA ablation (real vs real+synth, all seeds): the one evaluation of its models"


def load_adapter(directory: Path, expected: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    """Return the exact bytes that passed verification. Never reopen the file to load it."""
    record = json.loads((directory / "training.json").read_bytes())
    for key, value in expected.items():
        if key not in record or record[key] != value:
            raise ValueError(f"{directory}: training {key} mismatch")
    payload = (directory / "adapter.safetensors").read_bytes()
    if hashlib.sha256(payload).hexdigest() != record.get("adapter_sha256"):
        raise ValueError(f"{directory}: adapter checksum mismatch")
    return record, payload


def require_dev(path: Path, adapters: dict[str, str], inputs: dict[str, Any]) -> None:
    if not path.is_file():
        raise ValueError("run --role dev first")
    dev = json.loads(path.read_bytes())
    if (
        dev.get("role") != "dev"
        or (dev.get("ruler") or {}).get("passed") is not True
        or dev.get("adapters") != adapters
        or dev.get("inputs") != inputs
    ):
        raise ValueError(f"{path} is not a passed dev run of these adapters and inputs")


def check_available(report: Path) -> Path:
    marker = report.with_suffix(".attempt.json")
    for path in (marker, report, report.with_suffix(".md")):
        if os.path.lexists(path):
            raise ValueError(f"{path} exists: LoRA test evaluation already attempted")
    log = splits.DEFAULT_ACCESS_LOG
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            if json.loads(line).get("purpose") == PURPOSE:
                raise ValueError("LoRA test access already recorded")
    return marker


def claim_test(report: Path, attempt: dict[str, Any]) -> None:
    """One winner even if two processes passed the preflight together. Never remove on error."""
    marker = check_available(report)
    with marker.open("x", encoding="utf-8") as stream:
        json.dump(attempt, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def publish(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
