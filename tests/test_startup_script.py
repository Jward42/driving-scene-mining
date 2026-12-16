"""The start-up script of the batch machine, run against stand-ins for every command.

What is checked is the part that costs money when it is wrong: the machine has to turn
itself off after success, after failure and when it cannot learn what to do, and what is
finished has to be copied out before it does. The cloud itself is not part of this test.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "infra" / "gcp" / "startup.sh"

# Every stand-in writes its command line to a log and fails if a pattern in `fail` matches.
GENERIC = """#!/bin/bash
line="$(basename "$0") $*"
echo "$line" >>"$STUB/calls.log"
{extra}
if [ -s "$STUB/fail" ] && echo "$line" | grep -qE -f "$STUB/fail"; then exit 1; fi
exit 0
"""
EXTRA = {
    # 200 with the value of a key that has a file, 404 for one that has none.
    "curl": """
[ -e "$STUB/metadata-down" ] && exit 7
out=""; url=""
while [ $# -gt 0 ]; do
  case "$1" in -o) out=$2; shift 2 ;; -w|-m|-H) shift 2 ;; -s) shift ;; *) url=$1; shift ;; esac
done
key=${url##*/}
if [ -f "$STUB/metadata/$key" ]; then
  cat "$STUB/metadata/$key" >"$out"
  printf 200
else
  printf 404
fi
exit 0
""",
    "systemctl": """
case "$1" in
is-active) exit 3 ;;
is-enabled) if [ -e "$STUB/not-masked" ]; then echo enabled; else echo masked; fi; exit 0 ;;
esac
""",
    # The job leaves its record behind whether it succeeds or not.
    "docker": """
case "$*" in
info\\ --format*) echo "nvidia runc" ;;
*embed_job.py*) echo '{}' >"$DSM_WORK/artifacts/embeddings/job.jsonl" ;;
esac
""",
}
NAMES = [
    "curl", "systemctl", "docker", "gcloud", "shutdown", "nvidia-smi", "nvidia-ctk", "dpkg",
    "apt-get", "chown", "sleep", "sync", "gpg",
]  # fmt: skip

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")


class Machine:
    def __init__(self, root: Path) -> None:
        self.stub = root / "stub"
        self.work = root / "work"
        (self.stub / "bin").mkdir(parents=True)
        (self.stub / "metadata").mkdir()
        for name in NAMES:
            path = self.stub / "bin" / name
            path.write_text(GENERIC.format(extra=EXTRA.get(name, "")), encoding="utf-8")
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
        self.metadata(
            **{
                "dsm-bucket": "the-bucket",
                "dsm-registry": "registry.example",
                "dsm-tasks": "embed",
                "dsm-pipeline-image": "registry.example/pipeline@sha256:0",
                "dsm-roles": "dev",
                "dsm-workers": "8",
                "dsm-power-off": "true",
            }
        )

    def metadata(self, **values: str | None) -> None:
        for key, value in values.items():
            path = self.stub / "metadata" / key
            if value is None:
                path.unlink(missing_ok=True)
            else:
                path.write_text(value, encoding="utf-8")

    def fail(self, *patterns: str) -> None:
        (self.stub / "fail").write_text("\n".join(patterns) + "\n", encoding="utf-8")

    def boot(self) -> tuple[int, list[str]]:
        env = {
            "PATH": f"{self.stub / 'bin'}:/usr/bin:/bin",
            "STUB": str(self.stub),
            "DSM_WORK": str(self.work),
            "DSM_METADATA_URL": "http://metadata.invalid/attributes",
            "LANG": os.environ.get("LANG", "C.UTF-8"),
        }
        done = subprocess.run(
            ["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=120, check=False
        )
        log = self.stub / "calls.log"
        return done.returncode, log.read_text(encoding="utf-8").splitlines()

    def status(self) -> str:
        (path,) = (self.work / "logs").glob("boot-*.status")
        return path.read_text(encoding="utf-8").strip()


@pytest.fixture
def machine(tmp_path: Path) -> Machine:
    return Machine(tmp_path)


def position(calls: list[str], start: str) -> int:
    return next(i for i, call in enumerate(calls) if call.startswith(start))


def test_a_job_that_succeeds_is_copied_out_and_the_machine_turns_itself_off(
    machine: Machine,
) -> None:
    code, calls = machine.boot()

    assert code == 0
    assert machine.status() == "done"
    # The time limit is set before anything that can hang.
    assert position(calls, "shutdown -h +360") < position(calls, "dpkg")
    job = position(calls, "docker run")
    assert any("scripts/embed_job.py --roles dev --workers 8" in call for call in calls[job:])
    copied = position(calls, "gcloud storage rsync --recursive")
    assert calls[copied].endswith("gs://the-bucket/output/embeddings")
    logs = next(i for i, call in enumerate(calls) if call.endswith("gs://the-bucket/output/logs/"))
    assert logs > copied
    assert calls[-1] == "shutdown -h now"


def test_a_machine_that_cannot_read_its_metadata_turns_itself_off(machine: Machine) -> None:
    (machine.stub / "metadata-down").touch()

    code, calls = machine.boot()

    assert code == 1
    assert not any(call.startswith("docker") for call in calls)
    assert calls[-1] == "shutdown -h now"


def test_a_key_that_is_not_set_is_not_a_failed_lookup(machine: Machine) -> None:
    machine.metadata(**{"dsm-max-minutes": None, "dsm-bench-image": None})

    code, calls = machine.boot()

    assert code == 0
    assert machine.status() == "done"


def test_a_failed_job_still_leaves_its_record_and_its_log_in_the_bucket(machine: Machine) -> None:
    machine.fail("docker run .*embed_job")

    code, calls = machine.boot()

    assert code == 1
    assert machine.status() == "failed 1"
    assert any(call.endswith("gs://the-bucket/output/embeddings") for call in calls)
    assert any(call.endswith("gs://the-bucket/output/logs/") for call in calls)
    assert calls[-1] == "shutdown -h now"


def test_results_that_do_not_reach_the_bucket_fail_the_boot(machine: Machine) -> None:
    machine.fail("gcloud storage rsync")

    code, calls = machine.boot()

    assert code == 1
    assert machine.status() == "failed 1"
    assert sum(call.startswith("gcloud storage rsync") for call in calls) == 3  # three tries
    assert calls[-1] == "shutdown -h now"


def test_no_work_starts_while_an_upgrade_can_still_run(machine: Machine) -> None:
    (machine.stub / "not-masked").touch()

    code, calls = machine.boot()

    assert code == 1
    assert not any(call.startswith("docker run") for call in calls)
    assert calls[-1] == "shutdown -h now"


def test_no_work_starts_when_a_container_does_not_see_the_gpu(machine: Machine) -> None:
    machine.fail("docker run .*torch.cuda.is_available")

    code, calls = machine.boot()

    assert code == 1
    assert not any("embed_job.py" in call for call in calls)
    assert calls[-1] == "shutdown -h now"


def test_a_machine_without_a_task_does_not_wait(machine: Machine) -> None:
    machine.metadata(**{"dsm-tasks": ""})

    code, calls = machine.boot()

    assert code == 0
    assert not any(call.startswith("docker") for call in calls)
    assert calls[-1] == "shutdown -h now"


def test_only_an_explicit_false_keeps_the_machine_on(machine: Machine) -> None:
    machine.metadata(**{"dsm-power-off": "false"})

    code, calls = machine.boot()

    assert code == 0
    assert not any(call.startswith("shutdown") for call in calls)

    machine.metadata(**{"dsm-power-off": "no"})
    (machine.stub / "calls.log").unlink()
    _, calls = machine.boot()
    assert calls[-1] == "shutdown -h now"


def test_the_time_limit_comes_from_the_metadata(machine: Machine) -> None:
    machine.metadata(**{"dsm-max-minutes": "45"})

    _, calls = machine.boot()

    assert any(call.startswith("shutdown -h +45") for call in calls)
