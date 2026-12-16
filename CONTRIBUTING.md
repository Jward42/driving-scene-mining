# Working on this repository

## Environment

```bash
uv sync --locked          # exact versions from uv.lock
uv run pre-commit install # run the checks on every commit
```

`uv.lock` is committed. Change dependencies only through `uv add` / `uv remove`, and commit
`pyproject.toml` and `uv.lock` together.

## Everyday commands

All commands go through the task runner, so local runs and CI run the same thing.
CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push to `main`
and on every pull request, on a machine without a GPU and without the datasets: one job
runs `uv run poe check`, a second one runs the commit hooks on every file, scans every
commit for secrets (`uv run pre-commit run gitleaks-history --hook-stage manual --all-files`;
the hook that runs on commit reads staged changes only) and validates the Terraform
configuration. Tests marked `data`, `gpu` or `accel` run only locally.

| Command | What it does |
| --- | --- |
| `uv run poe check` | The first CI job: format check, lint, type check, unit tests |
| `uv run poe fmt` | Format in place |
| `uv run poe test` | Unit tests that need neither the datasets nor a GPU |
| `uv run poe test-all` | All tests, including those marked `data` and `gpu` |

## Branches and commits

- `main` always passes `poe check`.
- One branch per change, named `<type>/<short-topic>`, for example `feat/embedding-store`.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org):
  `<type>(<scope>): <summary>` with type one of `feat`, `fix`, `perf`, `refactor`, `test`,
  `docs`, `build`, `ci`, `chore`. The body says why, not what.
- Merge with `--no-ff` so each change stays visible as one unit in the history.
- User-visible changes get a line in `CHANGELOG.md` under "Unreleased".

## Data and results

- Datasets, embeddings and model weights are never committed. Large files are tracked with
  DVC; git holds only the small pointer files.
- A number goes into the README or a report only if a command in this repository produced
  it. Reports state how many runs a number is based on.
- Tuning (model choice, prompts, temperature, thresholds, query selection) reads the `dev`
  role, and the training pool where a report says so; never the test role. Test-role labels are locked in code; every read is appended to
  `splits/test_access_log.jsonl`, which is committed.

## Decisions

Design decisions with real alternatives are recorded in `docs/adr/`, one short file each.
