"""The CI workflow keeps the rules its header states."""

import re
import tomllib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
# Both spellings of the extension: GitHub runs either, and a file under the other one
# would otherwise be a workflow these tests never look at.
WORKFLOWS = sorted(
    path
    for path in (REPO_ROOT / ".github" / "workflows").iterdir()
    if path.suffix in (".yml", ".yaml")
)


def numbers(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def steps(workflow: dict) -> list[dict]:
    return [step for job in workflow["jobs"].values() for step in job["steps"]]


def test_there_is_a_workflow() -> None:
    assert [path.name for path in WORKFLOWS] == ["ci.yml"]


def test_every_action_is_pinned_to_a_commit_and_names_its_release() -> None:
    for path in WORKFLOWS:
        used = re.findall(r"^\s*-?\s*uses:\s*(\S+)(.*)$", path.read_text(), flags=re.MULTILINE)
        assert used
        for action, rest in used:
            # A full hash, and behind it the release a person can look up.
            assert re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", action), action
            assert re.fullmatch(r" # v\d+\.\d+\.\d+", rest), (action, rest)


def test_a_run_may_only_read_the_repository() -> None:
    for path in WORKFLOWS:
        workflow = yaml.safe_load(path.read_text())
        assert workflow["permissions"] == {"contents": "read"}
        for job in workflow["jobs"].values():
            assert "permissions" not in job  # no job widens what the file grants
            assert job["timeout-minutes"] <= 30
        for step in steps(workflow):
            if step.get("uses", "").startswith("actions/checkout@"):
                # The token is not left in the checkout for later steps to use.
                assert step["with"]["persist-credentials"] is False


def test_ci_runs_on_pushes_to_main_and_on_pull_requests() -> None:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text())
    # YAML reads the bare key `on` as the boolean true.
    triggers = workflow[True]
    assert triggers["push"] == {"branches": ["main"]}
    assert "pull_request" in triggers and "pull_request_target" not in triggers


def test_ci_runs_the_commands_people_run() -> None:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text())
    commands = {
        name: [step["run"] for step in job["steps"] if "run" in step]
        for name, job in workflow["jobs"].items()
    }
    assert set(commands) == {"check", "hooks"}
    # Every job installs its environment from the lock file, failing if the lock is stale,
    # before it runs anything else.
    for own in commands.values():
        assert own[0] == "uv sync --locked"
        assert not [c for c in own[1:] if "pip install" in c or "uv sync" in c]
    assert commands["check"][1:] == ["uv run poe check"]
    assert commands["hooks"][1:] == [
        "uv run pre-commit run --all-files --show-diff-on-failure",
        "uv run pre-commit run gitleaks-history --hook-stage manual --all-files",
        "uv run poe infra-check",
    ]


def test_the_secrets_scan_of_ci_reads_the_whole_history() -> None:
    """The commit hook reads staged changes, of which a checkout has none; CI runs a second
    hook that reads every commit, and checks out every commit for it."""
    config = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text())
    hooks = [hook for repo in config["repos"] for hook in repo["hooks"] if hook["id"] == "gitleaks"]
    on_commit, history = hooks
    assert "entry" not in on_commit and "stages" not in on_commit
    assert history["alias"] == "gitleaks-history" and history["stages"] == ["manual"]
    assert history["entry"].startswith("gitleaks git ") and "--staged" not in history["entry"]
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text())
    checkout = workflow["jobs"]["hooks"]["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@") and checkout["with"]["fetch-depth"] == 0


def test_the_tasks_ci_names_exist_and_check_runs_the_tests_without_data_or_gpu() -> None:
    tasks = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["tool"]["poe"]["tasks"]
    assert tasks["check"]["sequence"] == ["fmt-check", "lint", "typecheck", "test"]
    assert "not data and not gpu and not accel" in tasks["test"]["cmd"]
    assert "infra-check" in tasks


def test_terraform_in_ci_satisfies_the_configuration() -> None:
    workflow = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text())
    version = next(
        step["with"]["terraform_version"]
        for step in steps(workflow)
        if step.get("uses", "").startswith("hashicorp/setup-terraform@")
    )
    required = re.search(
        r'required_version\s*=\s*">=\s*([\d.]+)"', (REPO_ROOT / "infra/gcp/versions.tf").read_text()
    )
    assert required is not None
    assert numbers(version) >= numbers(required.group(1))
