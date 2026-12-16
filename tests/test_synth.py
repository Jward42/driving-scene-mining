"""Synthetic frames: the recipe file, the plan, the check and the counts of a run."""

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from dsm.data import folds, splits
from dsm.label.prompts import GROUND_TRUTH_VALUES, LABEL_TYPES, UNDEFINED
from dsm.synth import check, recipe, report

CONFIG = Path("configs/synth.s1.yaml")


def raw() -> dict[str, Any]:
    loaded: dict[str, Any] = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    return loaded


def small(**changes: Any) -> recipe.Config:
    doc = raw()
    doc["recipes"] = [
        {
            "name": "fog",
            "count": 5,
            "source": {"weather": ["clear"], "timeofday": ["daytime"]},
            "targets": [{"weather": "foggy", "timeofday": "night"}],
            "carries": ["weather", "timeofday"],
        },
        {
            "name": "lots",
            "count": 7,
            "source": {"scene": ["parking lot"]},
            "targets": [
                {"weather": "rainy", "timeofday": "night"},
                {"weather": "snowy", "timeofday": "daytime"},
            ],
            "carries": ["weather", "timeofday", "scene"],
        },
        {
            "name": "tunnel",
            "count": 2,
            "source": {"scene": ["tunnel"]},
            "targets": [{}],
            "carries": ["scene"],
        },
    ]
    return recipe.Config.model_validate(doc | changes)


def rows() -> list[dict[str, str]]:
    made = [
        {"image_id": f"day-{n}", "weather": "clear", "timeofday": "daytime", "scene": "highway"}
        for n in range(20)
    ]
    made += [
        {"image_id": f"lot-{n}", "weather": "clear", "timeofday": "daytime", "scene": "parking lot"}
        for n in range(3)
    ]
    made += [
        {"image_id": f"tun-{n}", "weather": UNDEFINED, "timeofday": UNDEFINED, "scene": "tunnel"}
        for n in range(4)
    ]
    return made


ALL = {row["image_id"] for row in rows()}


# --- the recipe file ---


def test_the_committed_recipe_file_is_accepted_and_named_after_its_version() -> None:
    config = recipe.load(CONFIG)
    assert config.total == sum(r.count for r in config.recipes) == 1700
    assert {net.model for net in (config.depth, config.canny)} == {
        "lllyasviel/control_v11f1p_sd15_depth",
        "lllyasviel/control_v11p_sd15_canny",
    }


def test_a_file_named_after_another_version_is_refused(tmp_path: Path) -> None:
    copied = tmp_path / "synth.s2.yaml"
    copied.write_text(CONFIG.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(ValueError, match="declares version"):
        recipe.load(copied)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"targets": [{"weather": "stormy"}]}, "not a class of the dataset"),
        ({"targets": [{"weather": "foggy"}]}, "no prompt asked for"),
        ({"source": {"season": ["winter"]}}, "unknown label type"),
        ({"source": {"weather": ["stormy"]}}, "needs values of the dataset"),
        ({"source": {"weather": []}}, "needs values of the dataset"),
        ({"carries": ["weather", "weather"]}, "each once"),
        ({"carries": ["season"]}, "each once"),
        ({"carries": ["weather", "timeofday", "scene"]}, "limited to defined scenes"),
        ({"count": 0}, "greater than 0"),
        ({"name": "Fog Day"}, "pattern"),
    ],
)
def test_a_recipe_the_plan_is_not_written_for_is_refused(
    change: dict[str, Any], message: str
) -> None:
    doc = raw()
    doc["recipes"] = [
        {
            "name": "fog",
            "count": 5,
            "source": {"weather": ["clear"]},
            "targets": [{"weather": "foggy", "timeofday": "night"}],
            "carries": ["weather", "timeofday"],
        }
        | change
    ]
    with pytest.raises(ValidationError, match=message):
        recipe.Config.model_validate(doc)


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("template", "a photo", "must contain"),
        ("template", "a photo of {scene} in {weather}", "must contain"),
        ("width", 770, "multiple of 8"),
        ("phrases", {"weather": {}, "timeofday": {}}, "cover exactly"),
        ("unknown", 1, "Extra inputs"),
    ],
)
def test_settings_outside_what_the_generator_reads_are_refused(
    key: str, value: Any, message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        recipe.Config.model_validate(raw() | {key: value})


def test_every_class_needs_a_phrase_and_recipe_names_are_unique() -> None:
    doc = raw()
    del doc["phrases"]["weather"]["foggy"]
    with pytest.raises(ValidationError, match="one phrase for each"):
        recipe.Config.model_validate(doc)
    doc = raw()
    doc["recipes"].append(copy.deepcopy(doc["recipes"][0]))
    with pytest.raises(ValidationError, match="duplicate recipe names"):
        recipe.Config.model_validate(doc)


# --- the plan ---


def test_the_plan_holds_the_asked_number_of_frames_with_unique_ids() -> None:
    jobs = recipe.plan(small(), rows(), ALL)
    assert [sum(j.recipe == name for j in jobs) for name in ("fog", "lots", "tunnel")] == [5, 7, 2]
    assert len({job.synth_id for job in jobs}) == len(jobs)
    assert recipe.jobs_table(jobs).num_rows == len(jobs)


def test_sources_match_the_recipe_and_come_from_the_allowed_ids_only() -> None:
    allowed = {f"day-{n}" for n in range(0, 20, 2)} | {"lot-0", "lot-1", "tun-3"}
    jobs = recipe.plan(small(), rows(), allowed)
    assert {job.source_id for job in jobs} <= allowed
    by_recipe = {job.recipe: job.source_id.split("-")[0] for job in jobs}
    assert by_recipe == {"fog": "day", "lots": "lot", "tunnel": "tun"}
    with pytest.raises(ValueError, match="no source image matches"):
        recipe.plan(small(), rows(), {"day-1"})


def test_a_frame_carries_only_the_labels_its_recipe_names() -> None:
    jobs = recipe.plan(small(), rows(), ALL)
    fog = next(job for job in jobs if job.recipe == "fog")
    assert fog.labels() == {"weather": "foggy", "timeofday": "night", "scene": UNDEFINED}
    lot = next(job for job in jobs if job.recipe == "lots")
    assert lot.labels() == {"weather": "rainy", "timeofday": "night", "scene": "parking lot"}
    tunnel = next(job for job in jobs if job.recipe == "tunnel")
    assert tunnel.labels() == {"weather": UNDEFINED, "timeofday": UNDEFINED, "scene": "tunnel"}


def test_the_prompt_names_the_scene_of_the_source_and_the_asked_conditions() -> None:
    config = small()
    jobs = recipe.plan(config, rows(), ALL)
    fog = next(job for job in jobs if job.recipe == "fog")
    for words in (
        config.phrases["scene"]["highway"],
        config.phrases["weather"]["foggy"],
        config.phrases["timeofday"]["night"],
        config.style,
    ):
        assert words in fog.prompt
    tunnel = next(job for job in jobs if job.recipe == "tunnel")
    assert all(p not in tunnel.prompt for p in config.phrases["weather"].values())


def test_a_source_used_again_gets_another_target_and_another_seed() -> None:
    jobs = [job for job in recipe.plan(small(), rows(), ALL) if job.recipe == "lots"]
    again: dict[str, list[recipe.Job]] = {}
    for job in jobs:
        again.setdefault(job.source_id, []).append(job)
    assert len(again) == 3  # three sources for seven frames
    for uses in again.values():
        assert len({(job.weather, job.timeofday) for job in uses[:2]}) == 2
        assert len({job.seed for job in uses}) == len(uses)
    # Also when the numbers of sources and of targets would bring the first target back.
    doc = small().model_dump()
    doc["recipes"][1]["targets"].append({"weather": "foggy", "timeofday": "daytime"})
    doc["recipes"][1]["count"] = 9
    plan = recipe.plan(recipe.Config.model_validate(doc), rows(), ALL)
    assert len({(j.source_id, j.weather) for j in plan if j.recipe == "lots"}) == 9


def test_the_plan_is_a_function_of_its_inputs() -> None:
    first = recipe.plan(small(), rows(), ALL)
    assert recipe.plan(small(), list(reversed(rows())), ALL) == first
    assert recipe.plan(small(seed=1), rows(), ALL) != first


# --- the check ---


def test_the_question_lists_every_value_of_the_dataset_and_no_target() -> None:
    text = check.question()
    for label_type in LABEL_TYPES:
        for value in GROUND_TRUTH_VALUES[label_type]:
            assert value in text
    assert json.loads(text[text.rindex("{") :]).keys() == set(LABEL_TYPES)


def test_replies_are_read_with_or_without_a_code_fence() -> None:
    wanted = {"weather": "foggy", "timeofday": "night", "scene": "highway"}
    assert check.parse(json.dumps(wanted)) == wanted
    assert check.parse(f"```json\n{json.dumps(wanted)}\n```") == wanted
    assert check.parse('{"weather": " Foggy", "timeofday": "night", "scene": "highway"}') == wanted


@pytest.mark.parametrize(
    "reply",
    [
        "it is foggy",
        '{"weather": "foggy", "timeofday": "night"}',
        '{"weather": "foggy", "timeofday": "night", "scene": "highway", "note": "x"}',
        '{"weather": "misty", "timeofday": "night", "scene": "highway"}',
        '{"weather": ["foggy"], "timeofday": "night", "scene": "highway"}',
        '{"weather": "foggy", "timeofday": "night", "scene": "highway"',
    ],
)
def test_a_reply_that_is_not_an_answer_fails_the_check(reply: str) -> None:
    with pytest.raises((check.AnswerError, json.JSONDecodeError)):
        check.parse(reply)
    carried = {"weather": "foggy", "timeofday": "night", "scene": UNDEFINED}
    row = check.judge("s1-a-0000", carried, reply)
    assert row["kept"] is False and row["failed"] == [check.UNREADABLE]


def test_a_frame_is_kept_only_if_every_carried_label_is_confirmed() -> None:
    carried = {"weather": "foggy", "timeofday": "night", "scene": UNDEFINED}

    def judged(**answer: str) -> dict[str, object]:
        base = {"weather": "foggy", "timeofday": "night", "scene": "highway"}
        return check.judge("s1-a-0000", carried, json.dumps(base | answer))

    assert judged()["kept"] is True
    assert judged(scene="tunnel")["kept"] is True  # not carried, not compared
    assert judged(weather="overcast")["failed"] == ["weather"]
    assert judged(weather="overcast", timeofday="daytime")["failed"] == ["weather", "timeofday"]
    with pytest.raises(ValueError, match="nothing to check"):
        check.judge("s1-a-0000", dict.fromkeys(LABEL_TYPES, UNDEFINED), "{}")


# --- the counts ---


def run() -> tuple[list[dict[str, Any]], list[dict[str, object]]]:
    jobs = [
        {"synth_id": j.synth_id, "recipe": j.recipe, **j.labels()}
        for j in recipe.plan(small(), rows(), ALL)
    ]
    checks = []
    for n, job in enumerate(jobs):
        answer = {t: job[t] for t in LABEL_TYPES}
        if job["recipe"] == "fog" and n < 2:
            answer["weather"] = "overcast"
        reply = (
            "no idea" if job["recipe"] == "tunnel" and n == len(jobs) - 1 else json.dumps(answer)
        )
        checks.append(check.judge(job["synth_id"], job, reply))
    return jobs, checks


def test_retention_is_kept_over_generated_overall_and_per_recipe() -> None:
    jobs, checks = run()
    summary = report.summarise(jobs, checks)
    assert (summary["generated"], summary["kept"]) == (14, 11)
    assert summary["retention"] == pytest.approx(11 / 14)
    assert summary["recipes"]["fog"] == {"generated": 5, "kept": 3, "retention": 0.6}
    assert summary["recipes"]["tunnel"]["kept"] == 1
    assert summary["unreadable_replies"] == 1
    assert summary["label_types"]["weather"] == {
        "carried": 12,
        "confirmed": 10,
        "share": pytest.approx(10 / 12),
    }
    assert summary["label_types"]["scene"]["carried"] == 9
    assert check.checks_table(checks).num_rows == 14


def test_a_frame_without_a_check_cannot_drop_out_of_the_denominator() -> None:
    jobs, checks = run()
    with pytest.raises(ValueError, match="one to one"):
        report.summarise(jobs, checks[:-1])
    with pytest.raises(ValueError, match="one to one"):
        report.summarise(jobs, [*checks, checks[0]])


def test_the_report_states_the_counts_and_what_they_are_not() -> None:
    jobs, checks = run()
    text = report.render(report.summarise(jobs, checks), config="configs/x.yaml", model="m")
    assert "14 frames generated, 11 kept (78.6%)" in text
    assert "| fog | 5 | 3 | 60.0% |" in text
    assert "not a measured accuracy" in text


# --- the committed recipe against the data ---


@pytest.mark.data
def test_the_committed_plan_reads_no_image_outside_the_fit_fold() -> None:
    columns = ["image_id", "weather", "timeofday", "scene"]
    labels = splits.load_labels("image_labels", folds.ROLE).select(columns).to_pylist()
    made = folds.split(splits.load_ids(folds.ROLE))
    jobs = recipe.plan(recipe.load(CONFIG), labels, set(made["fit"]))
    sources = {job.source_id for job in jobs}
    assert len(jobs) == 1700
    assert sources <= set(made["fit"])
    for other in (made["val"], splits.load_ids("dev"), splits.load_ids("test")):
        assert sources & set(other) == set()
