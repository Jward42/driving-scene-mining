"""The pipeline definition and the archive list are two files that must agree."""

import ast
import dataclasses
import json
import posixpath
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from dsm.calib import evaluate
from dsm.data import splits
from dsm.embed.spec import ModelSpec
from dsm.final import frozen
from dsm.label import probe
from dsm.label.textstore import text_store_path
from dsm.retrieval.queries import digest, load_query_set
from dsm.retrieval.store import query_store_path
from dsm.triage import evaluate as triage_evaluate
from tests.test_tuning import load_script

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_every_unpack_stage_matches_one_archive_entry() -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    declared = {(item["archive"], item["out"]) for item in stages["unpack"]["foreach"].values()}
    sources = json.loads((REPO_ROOT / "data_sources.json").read_text())["archives"]
    listed = {(entry["archive"], entry["unpack_to"]) for entry in sources}
    # A stage whose tracked archive differs from the one the script opens for the same
    # output would not be re-run when that archive changes.
    assert declared == listed
    assert len(declared) == len(stages["unpack"]["foreach"]) == len(sources)


def test_every_tracked_archive_has_a_pointer_file() -> None:
    sources = json.loads((REPO_ROOT / "data_sources.json").read_text())["archives"]
    for entry in sources:
        assert (REPO_ROOT / "data" / "raw" / (entry["archive"] + ".dvc")).is_file()


def test_model_selection_depends_on_exactly_the_configured_candidates() -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    config = yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())
    expected = set()
    for candidate in config["candidates"]:
        for mode in config["resize_modes"]:
            spec = ModelSpec(resize_mode=mode, **candidate)
            expected.add(f"artifacts/embeddings/{spec.slug}/dev")
            expected.add(
                str(
                    text_store_path(
                        Path("artifacts/text_embeddings"), spec.text_slug, "${item.prompts}"
                    )
                )
            )
    declared = {
        dep
        for dep in stages["select_model"]["do"]["deps"]
        if dep.startswith(("artifacts/embeddings/", "artifacts/text_embeddings/"))
    }
    # A candidate missing here would be compared from a stale store without DVC noticing.
    assert declared == expected


def test_model_comparison_runs_with_the_baseline_and_the_frozen_prompts() -> None:
    stage = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]["select_model"]
    labeling = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    runs = stage["foreach"]
    assert runs["baseline"]["prompts"] == "v0"
    assert runs["frozen"]["prompts"] == "${frozen_prompts}"
    assert labeling["frozen_prompts"] in labeling["prompt_versions"]
    assert len({run["report"] for run in runs.values()}) == len(runs)
    assert "--prompts configs/prompts/${item.prompts}.yaml" in stage["do"]["cmd"]
    assert "configs/prompts/${item.prompts}.yaml" in stage["do"]["deps"]


def test_embedding_stage_writes_where_the_code_looks() -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    template = next(iter(stages["embed_dev"]["outs"][0]))
    spec = ModelSpec(name="NAME", pretrained="TAG", resize_mode="squash")
    filled = (
        template.replace("${item.model.name}", spec.name)
        .replace("${item.model.pretrained}", spec.pretrained)
        .replace("${item.resize}", spec.resize_mode)
    )
    assert filled == f"artifacts/embeddings/{spec.slug}/dev"


def test_prompt_embedding_stage_writes_where_the_code_looks() -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    stage = stages["embed_prompts"]
    spec = ModelSpec(name="NAME", pretrained="TAG", resize_mode="squash")

    def fill(template: str) -> str:
        return (
            template.replace("${item.model.name}", spec.name)
            .replace("${item.model.pretrained}", spec.pretrained)
            .replace("${item.version}", "v9")
        )

    expected = text_store_path(Path("artifacts/text_embeddings"), spec.text_slug, "v9")
    assert fill(stage["outs"][0]) == str(expected)
    # The prompt file that is embedded is the one whose change re-runs the stage.
    assert "configs/prompts/v9.yaml" in fill(stage["cmd"])
    assert "configs/prompts/v9.yaml" in [fill(dep) for dep in stage["deps"]]
    assert stage["matrix"] == {"model": "${candidates}", "version": "${prompt_versions}"}


def test_prompt_tuning_reads_the_pinned_encoder_and_all_its_prompt_embeddings() -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    labeling = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    tuned_on = ModelSpec(**labeling["tuned_on"])

    def fill(template: str) -> str:
        for key, value in labeling["tuned_on"].items():
            template = template.replace("${tuned_on." + key + "}", value)
        return template

    deps = {fill(dep) for dep in stages["prompt_tuning"]["deps"]}
    assert not any("${" in dep for dep in deps)
    assert f"artifacts/embeddings/{tuned_on.slug}/dev" in deps
    # The directory that holds one file per version, so a new version re-runs the stage.
    text_dir = text_store_path(Path("artifacts/text_embeddings"), tuned_on.text_slug, "v0").parent
    assert str(text_dir) in deps
    assert {"configs/labeling.yaml", "configs/prompts"} <= deps
    # No file or directory of the test role, wherever in the path it is named.
    for dep in deps:
        parts = {Path(part).stem for part in Path(dep).parts}
        assert "test" not in parts, f"tuning must not depend on test data: {dep}"


def test_prompts_were_tuned_on_a_store_of_the_selected_model() -> None:
    labeling = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    config = yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())
    tuned_on = ModelSpec(**labeling["tuned_on"])
    assert (tuned_on.name, tuned_on.pretrained) == (
        config["selected"]["name"],
        config["selected"]["pretrained"],
    )
    assert tuned_on.resize_mode in config["resize_modes"]


def test_frozen_prompt_set_is_the_one_the_committed_scores_pick() -> None:
    labeling = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    scores = json.loads((REPO_ROOT / "reports/prompt_tuning.json").read_text())
    assert list(scores) == sorted(labeling["prompt_versions"])
    best = max(labeling["prompt_versions"], key=lambda v: scores[v]["mean_macro_f1"])
    assert labeling["frozen_prompts"] == best


def test_lock_file_holds_exactly_the_stages_of_the_pipeline() -> None:
    from dvc.repo import Repo

    with Repo(str(REPO_ROOT)) as repo:
        defined = {stage.name for stage in repo.index.stages if getattr(stage, "name", None)}
    locked = set(yaml.safe_load((REPO_ROOT / "dvc.lock").read_text())["stages"])
    # An entry of a stage that was renamed or removed keeps hashes for outputs that an
    # active stage also claims, and the lock file then says two things about one file.
    assert locked == defined


def test_full_extraction_covers_the_roles_the_comparison_left_out() -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    config = yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())
    stage = stages["embed_full"]
    selected = ModelSpec(**config["selected"])
    # Together with the dev stores of the comparison, every role is embedded exactly once.
    assert sorted([*stage["foreach"], "dev"]) == sorted(["probe_train", "dev", "test"])

    def fill(template: str, role: str) -> str:
        for key, value in config["selected"].items():
            template = template.replace("${selected." + key + "}", value)
        return template.replace("${item}", role)

    for role in stage["foreach"]:
        (out,) = (fill(next(iter(o)), role) for o in stage["do"]["outs"])
        assert out == f"artifacts/embeddings/{selected.slug}/{role}"
        command = fill(stage["do"]["cmd"], role)
        assert "${" not in command
        # The command is given the selected encoder in full, and the role.
        assert command.split()[2:] == [
            *("--name", selected.name),
            *("--pretrained", selected.pretrained),
            *("--resize-mode", selected.resize_mode),
            *("--role", role),
        ]
    # Embedding needs image ids and pixels only; no label table may be among the inputs.
    assert not any("image_labels" in dep or "objects" in dep for dep in stage["do"]["deps"])


def test_selected_encoder_is_one_of_the_compared_candidates() -> None:
    config = yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())
    selected = ModelSpec(**config["selected"])
    assert {"name": selected.name, "pretrained": selected.pretrained} in config["candidates"]
    assert selected.resize_mode in config["resize_modes"]


def _imported_project_files(source: Path) -> set[Path]:
    """Files under src/dsm that ``source`` imports, directly."""
    found: set[Path] = set()
    for node in ast.walk(ast.parse(source.read_text())):
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            # `from dsm.data import splits` may name a submodule or an attribute.
            names = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        for name in names:
            if name != "dsm" and not name.startswith("dsm."):
                continue
            module = REPO_ROOT / "src" / Path(*name.split("."))
            if module.with_suffix(".py").is_file():
                found.add(module.with_suffix(".py"))
    return found


def _import_closure(script: Path) -> set[Path]:
    seen: set[Path] = set()
    todo = [script]
    while todo:
        for path in _imported_project_files(todo.pop()):
            if path not in seen:
                seen.add(path)
                todo.append(path)
    return seen


def _script_stages() -> Iterator[tuple[str, Path, list[str]]]:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    for name, stage in stages.items():
        body = stage.get("do", stage)
        script = next(word for word in body["cmd"].split() if word.startswith("scripts/"))
        deps = [dep for dep in body["deps"] if "${" not in dep]
        yield name, REPO_ROOT / script, deps


@pytest.mark.parametrize(("name", "script", "deps"), list(_script_stages()))
def test_stage_depends_on_all_project_code_its_script_imports(
    name: str, script: Path, deps: list[str]
) -> None:
    # DVC re-runs a stage only when a declared dependency changes. Code that the script
    # imports but the stage does not declare could change without the output being rebuilt.
    declared = [REPO_ROOT / dep for dep in deps]
    assert script in declared, f"{name}: the script itself is not a dependency"
    closure = _import_closure(script)
    assert closure, f"{name}: no project import found in {script.name}; the check would be empty"
    uncovered = sorted(
        str(path.relative_to(REPO_ROOT))
        for path in closure
        if not any(path == dep or dep in path.parents for dep in declared)
    )
    assert not uncovered, f"{name} does not declare {uncovered}"


def test_import_closure_cannot_be_bypassed() -> None:
    # The closure above follows absolute `dsm...` imports to module files. Two things
    # would slip past it: relative imports, and code placed in a package __init__.py.
    # Both are ruled out here instead of being half-supported there.
    sources = [*(REPO_ROOT / "src").rglob("*.py"), *(REPO_ROOT / "scripts").glob("*.py")]
    assert len(sources) > 20
    for source in sources:
        tree = ast.parse(source.read_text())
        relative = [
            node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level
        ]
        assert not relative, f"{source.relative_to(REPO_ROOT)} uses a relative import"
        if source.name == "__init__.py":
            # A docstring and plain constants such as __version__ are not code that runs.
            code = [
                node
                for node in tree.body
                if not (
                    isinstance(node, ast.Expr | ast.Assign) and isinstance(node.value, ast.Constant)
                )
            ]
            assert not code, f"{source.relative_to(REPO_ROOT)} contains code"


def test_linear_probe_reads_training_and_dev_inputs_of_the_selected_encoder() -> None:
    stage = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]["linear_probe"]
    config = yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())
    labeling = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    selected = ModelSpec(**config["selected"])

    def fill(template: str) -> str:
        for key, value in config["selected"].items():
            template = template.replace("${selected." + key + "}", value)
        return template.replace("${frozen_prompts}", labeling["frozen_prompts"])

    deps = {fill(dep) for dep in stage["deps"]}
    assert not any("${" in dep for dep in deps)
    assert {
        f"artifacts/embeddings/{selected.slug}/probe_train",
        f"artifacts/embeddings/{selected.slug}/dev",
        "artifacts/bdd100k/image_labels/probe_train.parquet",
        "artifacts/bdd100k/image_labels/dev.parquet",
        "configs/probe.yaml",
        "reports/prompt_tuning.json",
        "configs/labeling.yaml",
        f"configs/prompts/{labeling['frozen_prompts']}.yaml",
    } <= deps
    text_file = text_store_path(
        Path("artifacts/text_embeddings"), selected.text_slug, labeling["frozen_prompts"]
    )
    assert str(text_file) in deps
    for dep in deps:
        parts = {Path(part).stem for part in Path(dep).parts}
        assert "test" not in parts, f"probes must not depend on test data: {dep}"
    # The script's own defaults are what the stage runs, so its cache is the persisted output.
    assert stage["cmd"] == "python scripts/linear_probe.py"
    outs = {fill(next(iter(out))): next(iter(out.values())) for out in stage["outs"]}
    assert outs[f"artifacts/probe/{selected.slug}"] == {"persist": True}
    assert outs["reports/linear_probe.md"] == {"cache": False}
    assert outs["reports/linear_probe_units.json"] == {"cache": False}
    assert [next(iter(m)) for m in stage["metrics"]] == ["reports/linear_probe.json"]


def test_probe_config_is_accepted_and_spans_the_planned_budgets() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs/probe.yaml").read_text())
    config = probe.ProbeConfig(
        budgets=tuple(raw["budgets"]),
        seeds=raw["seeds"],
        alphas=tuple(float(a) for a in raw["alphas"]),
        folds=raw["folds"],
        tol=float(raw["tolerance"]),
        threads=raw["threads"],
    )
    assert config.budgets == (50, 200, 1000) and config.seeds == 5
    # The second run the report compares with is a committed file, declared to the pipeline,
    # holds exactly the probes the settings plan, and differs in the number of threads only.
    path = raw["sensitivity"]["units"]
    stage = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]["linear_probe"]
    assert path in stage["deps"]
    reference = probe.run_from_record(json.loads((REPO_ROOT / path).read_text()))
    planned = probe.units(config, ["weather", "timeofday", "scene"])
    assert [(r.label_type, r.budget, r.seed) for r in reference.results] == planned
    settings = dict(reference.identity["config"])  # type: ignore[call-overload]
    assert settings.pop("threads") == 1 != config.threads
    assert settings == {
        k: v
        for k, v in json.loads(json.dumps(dataclasses.asdict(config))).items()
        if k != "threads"
    }
    # The pipeline's own run is of the same data and procedure as the reference.
    own = json.loads((REPO_ROOT / "reports/linear_probe_units.json").read_text())["identity"]
    assert own["data"] == reference.identity["data"]
    assert own["procedure"] == reference.identity["procedure"]


def test_calibration_reads_dev_and_training_pool_of_the_selected_encoder() -> None:
    stage = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]["calibration"]
    config = yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())
    labeling = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    selected = ModelSpec(**config["selected"])

    def fill(template: str) -> str:
        for key, value in config["selected"].items():
            template = template.replace("${selected." + key + "}", value)
        return template.replace("${frozen_prompts}", labeling["frozen_prompts"])

    deps = {fill(dep) for dep in stage["deps"]}
    assert not any("${" in dep for dep in deps)
    text_file = text_store_path(
        Path("artifacts/text_embeddings"), selected.text_slug, labeling["frozen_prompts"]
    )
    assert {
        f"artifacts/embeddings/{selected.slug}/probe_train",
        f"artifacts/embeddings/{selected.slug}/dev",
        "artifacts/bdd100k/image_labels/probe_train.parquet",
        "artifacts/bdd100k/image_labels/dev.parquet",
        "configs/calibration.yaml",
        "reports/prompt_tuning.json",
        "configs/labeling.yaml",
        f"configs/prompts/{labeling['frozen_prompts']}.yaml",
        str(text_file),
    } <= deps
    for dep in deps:
        parts = {Path(part).stem for part in Path(dep).parts}
        assert "test" not in parts, f"calibration must not depend on test data: {dep}"
    assert stage["cmd"] == "python scripts/calibrate.py"
    outs = {next(iter(out)): next(iter(out.values())) for out in stage["outs"]}
    assert outs == {
        "reports/calibration.md": {"cache": False},
        "reports/figures/calibration.png": {"cache": False},
    }
    assert [next(iter(m)) for m in stage["metrics"]] == ["reports/calibration.json"]


def test_calibration_config_is_the_one_behind_the_committed_record() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs/calibration.yaml").read_text())
    selected = ModelSpec(
        **yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())["selected"]
    )
    assert raw["native_scale"]["encoder"] == selected.text_model_id
    settings = evaluate.Settings(
        native_scale=float(raw["native_scale"]["value"]),
        low=float(raw["search"]["low"]),
        high=float(raw["search"]["high"]),
        bins=raw["bins"],
        folds=raw["folds"],
        seed=raw["seed"],
        resamples=raw["bootstrap"]["resamples"],
        level=float(raw["bootstrap"]["level"]),
    )
    record = json.loads((REPO_ROOT / "reports/calibration.json").read_text())
    assert record["settings"] == dataclasses.asdict(settings)
    # The scales belong to the scores of the selected encoder and the frozen prompts.
    selected = ModelSpec(
        **yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())["selected"]
    )
    labeling = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    assert (record["encoder"], record["prompts"]) == (selected.model_id, labeling["frozen_prompts"])
    for label_type in ("weather", "timeofday", "scene"):
        entry = record[label_type]
        # The scale later steps read is the one both fitted rows were scored with.
        assert entry["fit"]["in_sample"]["scales"] == [entry["scale"]]
        assert entry["held_out"]["fitted"]["scales"] == [entry["scale"]]
        assert entry["fit"]["native"]["scales"] == [settings.native_scale]
        assert settings.low < entry["scale"] < settings.high


# The two sets of thresholds: stage -> (config and output name, role chosen on, role checked on).
TRIAGE_STAGES = {
    "triage": ("triage", "dev", "probe_train"),
    "triage_pool": ("triage_pool", "probe_train", "dev"),
}


@pytest.mark.parametrize("name", TRIAGE_STAGES)
def test_triage_reads_the_fitted_scales_and_no_test_data(name: str) -> None:
    stage = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"][name]
    stem = TRIAGE_STAGES[name][0]
    config = yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())
    labeling = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    selected = ModelSpec(**config["selected"])

    def fill(template: str) -> str:
        for key, value in config["selected"].items():
            template = template.replace("${selected." + key + "}", value)
        return template.replace("${frozen_prompts}", labeling["frozen_prompts"])

    deps = {fill(dep) for dep in stage["deps"]}
    assert not any("${" in dep for dep in deps)
    assert {
        f"artifacts/embeddings/{selected.slug}/probe_train",
        f"artifacts/embeddings/{selected.slug}/dev",
        "artifacts/bdd100k/image_labels/probe_train.parquet",
        "artifacts/bdd100k/image_labels/dev.parquet",
        f"configs/{stem}.yaml",
        "reports/calibration.json",
        f"configs/prompts/{labeling['frozen_prompts']}.yaml",
    } <= deps
    # Each stage reads its own config and not the other's.
    assert {d for d in deps if d.startswith("configs/triage")} == {f"configs/{stem}.yaml"}
    for dep in deps:
        parts = {Path(part).stem for part in Path(dep).parts}
        assert "test" not in parts, f"triage must not depend on test data: {dep}"
    written = {
        "--report": f"reports/{stem}.md",
        "--metrics": f"reports/{stem}.json",
        "--figure": f"reports/figures/{stem}.png",
    }
    if name == "triage":
        # The script's defaults.
        assert stage["cmd"] == "python scripts/triage.py"
    else:
        words = stage["cmd"].split()
        assert words[:2] == ["python", "scripts/triage.py"]
        options = dict(zip(words[2::2], words[3::2], strict=True))
        assert options == {"--config": f"configs/{stem}.yaml"} | written
    outs = {next(iter(out)): next(iter(out.values())) for out in stage["outs"]}
    assert outs == {written["--report"]: {"cache": False}, written["--figure"]: {"cache": False}}
    assert [next(iter(m)) for m in stage["metrics"]] == [written["--metrics"]]


def test_the_two_triage_stages_differ_in_their_roles_only() -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    first, second = (
        {d.replace("triage_pool", "triage") for d in stages[name]["deps"]} for name in TRIAGE_STAGES
    )
    assert first == second
    configs = [
        yaml.safe_load((REPO_ROOT / f"configs/{stem}.yaml").read_text())
        for stem, _, _ in TRIAGE_STAGES.values()
    ]
    # Same targets and levels: the final report shows the sets side by side.
    for key in ("targets", "guard_level", "interval_level"):
        assert configs[0][key] == configs[1][key]
    roles = [(c["fit_role"], c["check_role"]) for c in configs]
    assert roles == [(fit, check) for _, fit, check in TRIAGE_STAGES.values()]
    # The final evaluation reads exactly these two records, one set per open role.
    defaults = load_script("final_eval").build_parser().parse_args(["--role", "dev"])
    assert defaults.triage == [
        Path(f"reports/{stem}.json") for stem, _, _ in TRIAGE_STAGES.values()
    ]
    chosen_on = [json.loads((REPO_ROOT / path).read_text())["fit_role"] for path in defaults.triage]
    assert sorted(chosen_on) == sorted(splits.OPEN_ROLES)


@pytest.mark.parametrize("name", TRIAGE_STAGES)
def test_triage_config_is_the_one_behind_the_committed_record(name: str) -> None:
    stem, fit_role, check_role = TRIAGE_STAGES[name]
    raw = yaml.safe_load((REPO_ROOT / f"configs/{stem}.yaml").read_text())
    settings = triage_evaluate.Settings(
        targets=tuple(float(t) for t in raw["targets"]),
        guard_level=float(raw["guard_level"]),
        interval_level=float(raw["interval_level"]),
    )
    record = json.loads((REPO_ROOT / f"reports/{stem}.json").read_text())
    assert (raw["fit_role"], raw["check_role"]) == (fit_role, check_role)
    assert (record["fit_role"], record["check_role"]) == (fit_role, check_role)
    assert record["settings"] == {
        "targets": list(settings.targets),
        "guard_level": settings.guard_level,
        "interval_level": settings.interval_level,
    }
    calibration = json.loads((REPO_ROOT / "reports/calibration.json").read_text())
    # The confidences the thresholds refer to are those of the committed fitted scales.
    assert record["scales"] == {t: calibration[t]["scale"] for t in record["scales"]}
    assert (record["encoder"], record["prompts"]) == (
        calibration["encoder"],
        calibration["prompts"],
    )
    assert record["native_scale"] == calibration["settings"]["native_scale"]
    assert set(record["scales"]) == {"weather", "timeofday", "scene"}
    for label_type in record["scales"]:
        rules = record[label_type]["rules"]
        assert len(rules) == len(settings.targets) * len(triage_evaluate.RULES)


def test_retrieval_stages_read_the_configured_queries_and_no_test_data() -> None:
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    config = yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())
    raw = yaml.safe_load((REPO_ROOT / "configs/retrieval.yaml").read_text())
    selected = ModelSpec(**config["selected"])

    def fill(template: str) -> str:
        for key, value in config["selected"].items():
            template = template.replace("${selected." + key + "}", value)
        return template.replace("${queries}", raw["queries"])

    query_file = f"configs/queries/{raw['queries']}.yaml"
    embedded = str(
        query_store_path(Path("artifacts/text_embeddings"), selected.text_slug, raw["queries"])
    )
    # The sentences are embedded with the selected model, and written where scoring looks.
    embed = stages["embed_queries"]
    assert fill(embed["cmd"]) == (
        f"python scripts/embed_queries.py --name {selected.name} "
        f"--pretrained {selected.pretrained} --queries {query_file}"
    )
    assert query_file in {fill(dep) for dep in embed["deps"]}
    assert [fill(out) for out in embed["outs"]] == [embedded]

    stage = stages["retrieval"]
    deps = {fill(dep) for dep in stage["deps"]}
    assert not any("${" in dep for dep in deps)
    assert {
        f"artifacts/embeddings/{selected.slug}/probe_train",
        f"artifacts/embeddings/{selected.slug}/dev",
        "artifacts/bdd100k/image_labels/probe_train.parquet",
        "artifacts/bdd100k/image_labels/dev.parquet",
        "configs/retrieval.yaml",
        "configs/embed.yaml",
        query_file,
        embedded,
    } <= deps
    # Neither stage may reach test data: not a file of the test role, and not a directory
    # that holds one, such as the label store as a whole.
    holds_test_labels = {
        "artifacts",
        "artifacts/bdd100k",
        "artifacts/bdd100k/image_labels",
        "artifacts/bdd100k/objects",
        "artifacts/embeddings",
        f"artifacts/embeddings/{selected.slug}",
    }
    for name in ("embed_queries", "retrieval"):
        for dep in {fill(dep) for dep in stages[name]["deps"]}:
            parts = {Path(part).stem for part in Path(dep).parts}
            assert "test" not in parts, f"{name} must not depend on test data: {dep}"
            assert posixpath.normpath(dep) not in holds_test_labels, f"{name} reads all of {dep}"
    # However such a directory is spelled.
    assert posixpath.normpath("./artifacts//bdd100k/image_labels/") in holds_test_labels
    assert stage["cmd"] == "python scripts/retrieval.py"
    outs = {next(iter(out)): next(iter(out.values())) for out in stage["outs"]}
    assert outs == {
        "reports/retrieval.md": {"cache": False},
        "reports/figures/retrieval.png": {"cache": False},
    }
    assert [next(iter(m)) for m in stage["metrics"]] == ["reports/retrieval.json"]


def test_retrieval_config_is_the_one_behind_the_committed_record() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs/retrieval.yaml").read_text())
    selected = ModelSpec(
        **yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())["selected"]
    )
    query_set = load_query_set(REPO_ROOT / "configs/queries" / f"{raw['queries']}.yaml")
    record = json.loads((REPO_ROOT / "reports/retrieval.json").read_text())
    assert (record["encoder"], record["queries"]) == (selected.model_id, query_set.version)
    # The numbers belong to the query set as it is pinned and as it is in the repository.
    assert record["queries_sha256"] == raw["queries_sha256"] == digest(query_set)
    assert record["settings"] == {
        "ks": raw["ks"],
        "min_relevant": raw["min_relevant"],
        "resamples": raw["bootstrap"]["resamples"],
        "level": raw["bootstrap"]["level"],
        "seed": raw["seed"],
        "subset_draws": raw["subsets"]["draws"],
    }
    assert list(record["roles"]) == ["dev", "probe_train"]
    for role in record["roles"].values():
        assert sorted(role["queries"]) == sorted(query.id for query in query_set.queries)
        for entry in role["queries"].values():
            assert [at["k"] for at in entry["at"]] == raw["ks"]
            # Shares and rates exactly where the pool holds enough relevant images; counts
            # everywhere.
            enough = entry["n_relevant"] >= raw["min_relevant"]
            assert (entry["prevalence"] is not None) == enough
            for at in entry["at"]:
                assert 0 <= at["hits"] <= min(at["k"], entry["n_relevant"])
                for name in ("precision", "ceiling", "recall", "lift", "precision_interval"):
                    assert (at[name] is not None) == enough, (name, at)
                if enough:
                    assert at["precision"] <= at["ceiling"] <= 1
    # The larger pool is scored in parts of the size of the smaller one's pool per query.
    small, large = (record["roles"][role]["queries"] for role in ("dev", "probe_train"))
    for query_id, entry in large.items():
        assert small[query_id]["subsets"] is None
        if entry["n_relevant"] < raw["min_relevant"]:
            assert entry["subsets"] is None
            continue
        assert entry["subsets"]["size"] == small[query_id]["n"]
        assert entry["subsets"]["draws"] == raw["subsets"]["draws"]


def test_rehearsals_cover_both_open_roles_and_read_no_test_data() -> None:
    stage = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]["final_rehearsal"]
    config = yaml.safe_load((REPO_ROOT / "configs/embed.yaml").read_text())
    labeling = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    raw = yaml.safe_load((REPO_ROOT / "configs/retrieval.yaml").read_text())
    selected = ModelSpec(**config["selected"])
    script = (REPO_ROOT / "scripts/final_eval.py").read_text()
    # The two roles the earlier records hold numbers for, under the names the script uses.
    assert stage["foreach"] == ["dev", "probe_train"]
    assert 'FIT_ROLE = "dev"' in script and 'CHECK_ROLE = "probe_train"' in script
    body = stage["do"]
    predictions = "artifacts/final/${item}/predictions.parquet"
    assert (
        body["cmd"] == f"python scripts/final_eval.py --role ${{item}} --predictions {predictions}"
    )

    def fill(template: str) -> str:
        for key, value in config["selected"].items():
            template = template.replace("${selected." + key + "}", value)
        template = template.replace("${frozen_prompts}", labeling["frozen_prompts"])
        return template.replace("${queries}", raw["queries"])

    deps = {fill(dep) for dep in body["deps"]}
    assert not any("${" in dep for dep in deps)
    prompts = labeling["frozen_prompts"]
    assert {
        # The record carries one digest of the whole package.
        "src/dsm",
        "configs/embed.yaml",
        "configs/labeling.yaml",
        "configs/probe.yaml",
        f"configs/prompts/{prompts}.yaml",
        f"configs/queries/{raw['queries']}.yaml",
        "reports/calibration.json",
        # Both sets of thresholds.
        "reports/triage.json",
        "reports/triage_pool.json",
        "reports/retrieval.json",
        "reports/prompt_tuning.json",
        "reports/linear_probe.json",
        # Every probe on its own, and the printed tables of the frozen prompt set.
        "reports/linear_probe_units.json",
        f"reports/prompts/{prompts}.md",
        f"artifacts/embeddings/{selected.slug}/probe_train",
        f"artifacts/embeddings/{selected.slug}/dev",
        str(text_store_path(Path("artifacts/text_embeddings"), selected.text_slug, prompts)),
        str(
            query_store_path(Path("artifacts/text_embeddings"), selected.text_slug, raw["queries"])
        ),
        # The probes the dev rehearsal has to find again.
        f"artifacts/probe/{selected.slug}",
        "artifacts/bdd100k/image_labels/probe_train.parquet",
        "artifacts/bdd100k/image_labels/dev.parquet",
        # What the role ids and every label read are verified against.
        "artifacts/bdd100k/splits.parquet",
        "artifacts/bdd100k/store.json",
        "splits/manifest.json",
        "uv.lock",
        # What a reviewer of the disagreements will be asked: fixed before the evaluation.
        "configs/error_analysis.yaml",
    } <= deps
    holds_test_labels = {
        "artifacts",
        "artifacts/bdd100k",
        "artifacts/bdd100k/image_labels",
        "artifacts/bdd100k/objects",
        "artifacts/embeddings",
        f"artifacts/embeddings/{selected.slug}",
        "artifacts/probe",
    }
    for dep in deps:
        parts = {Path(part).stem for part in Path(dep).parts}
        assert "test" not in parts, f"a rehearsal must not depend on test data: {dep}"
        assert posixpath.normpath(dep) not in holds_test_labels, f"a rehearsal reads all of {dep}"
    outs = {
        (out if isinstance(out, str) else next(iter(out))): (
            None if isinstance(out, str) else next(iter(out.values()))
        )
        for out in body["outs"]
    }
    # The table of labels holds no image but is as large as the role, so it is cached.
    assert outs == {"reports/final_${item}.md": {"cache": False}, predictions: None}
    assert [next(iter(m)) for m in body["metrics"]] == ["reports/final_${item}.json"]
    # The evaluation of the test role writes next to them and is no stage's output.
    stages = yaml.safe_load((REPO_ROOT / "dvc.yaml").read_text())["stages"]
    for name, other in stages.items():
        declared = other.get("do", other)
        for out in [*declared.get("outs", []), *declared.get("metrics", [])]:
            path = out if isinstance(out, str) else next(iter(out))
            assert "final_test" not in path, f"{name} would run the test evaluation again"
        assert "--unlock-test" not in declared["cmd"]
        # No other stage runs the script: its role would then be one nobody checked here.
        assert ("scripts/final_eval.py" in declared["cmd"]) == (name == "final_rehearsal")


@pytest.mark.parametrize("role", splits.OPEN_ROLES)
def test_committed_rehearsals_are_of_the_code_and_the_frozen_files_as_they_are(role: str) -> None:
    """The evaluation of the test role starts only from rehearsals of exactly this code.

    A record that was made before the last change to the package says nothing about it; the
    pipeline makes a new one (`dvc repro final_rehearsal`), and this is what notices when
    that was forgotten. Needs no data: the digests are of files in the repository.
    """
    record = json.loads((REPO_ROOT / f"reports/final_{role}.json").read_text())
    assert record["role"] == role and record["rehearsal"]["values_compared"] > 0
    script = REPO_ROOT / "scripts/final_eval.py"
    assert record["frozen"]["code"] == frozen.code_digest(
        [REPO_ROOT / "src/dsm", script], REPO_ROOT
    )
    files = record["frozen"]["files"]
    # Exactly the files the evaluation takes as given, named from the repository root: a
    # record that left one out would not notice a change to it.
    labeling = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    queries = json.loads((REPO_ROOT / "reports/retrieval.json").read_text())["queries"]
    defaults = load_script("final_eval").build_parser().parse_args(["--role", role])
    assert sorted(files) == sorted(
        [
            str(defaults.encoder),
            str(defaults.labeling),
            str(defaults.probe_config),
            str(defaults.prompts_dir / f"{labeling['frozen_prompts']}.yaml"),
            str(defaults.queries_dir / f"{queries}.yaml"),
            str(defaults.calibration),
            *(str(path) for path in defaults.triage),
            str(defaults.retrieval),
            str(defaults.lock_file),
            str(defaults.review_protocol),
        ]
    )
    assert len(files) == 11 and not any(Path(name).is_absolute() for name in files)
    as_they_are = frozen.file_digests([REPO_ROOT / path for path in files])
    assert list(files.values()) == list(as_they_are.values())
