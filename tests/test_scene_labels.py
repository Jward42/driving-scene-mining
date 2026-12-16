"""The table of automatic scene labels and its settings."""

from pathlib import Path

import numpy as np
import pytest

from dsm.calib import temperature
from dsm.catalog import semantics, settings
from dsm.schemas import SCENE_SEMANTICS
from dsm.triage.policy import Policy

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_labels_carry_confidence_margin_and_the_decision_of_the_rule() -> None:
    # Two classes on two axes. Image "a" lies on the first axis, "b" between the axes and a
    # little nearer to the second, "c" on the second.
    matrix = np.eye(2, dtype=np.float32)
    embeddings = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]], dtype=np.float32)
    scale = 4.0
    # Class "x" is accepted from 0.9 on, class "y" never.
    rule = Policy(target=0.9, per_class=True, guarded=False, thresholds=(0.9, np.inf))
    table = semantics.label_images(
        ["a", "b", "c"],
        embeddings,
        {"weather": semantics.LabelType(["x", "y"], matrix, scale, rule)},
        model_id="model",
        prompt_version="v9",
    )
    assert table.schema.equals(SCENE_SEMANTICS)
    rows = table.to_pylist()
    assert [(r["image_id"], r["label"]) for r in rows] == [("a", "x"), ("b", "y"), ("c", "y")]
    # softmax(4 * [1, 0]) and softmax(4 * [0.6, 0.8]), worked out by hand.
    sure = 1 / (1 + np.exp(-4.0))
    unsure = 1 / (1 + np.exp(-0.8))
    assert [r["confidence"] for r in rows] == pytest.approx([sure, unsure, sure], abs=1e-6)
    assert [r["margin"] for r in rows] == pytest.approx(
        [2 * sure - 1, 2 * unsure - 1, 2 * sure - 1], abs=1e-6
    )
    assert sure > 0.9
    assert [r["auto_accepted"] for r in rows] == [True, False, False]
    assert {(r["model_id"], r["prompt_version"], r["label_type"]) for r in rows} == {
        ("model", "v9", "weather")
    }


def test_the_decision_is_made_before_the_confidence_is_rounded_for_storage() -> None:
    # The confidence of the one image, softmax(4 * [1, 0]), is not a single-precision
    # number. With the threshold exactly on it the label is accepted, and the stored copy
    # of the confidence lies on the other side: the column, not the comparison, is the record.
    exact = float(np.exp(temperature.log_probabilities(np.array([[1.0, 0.0]]), 4.0))[0, 0])
    assert float(np.float32(exact)) < exact
    rule = Policy(target=0.9, per_class=True, guarded=False, thresholds=(exact, np.inf))
    table = semantics.label_images(
        ["a"],
        np.array([[1.0, 0.0]], dtype=np.float32),
        {"weather": semantics.LabelType(["x", "y"], np.eye(2, dtype=np.float32), 4.0, rule)},
        model_id="model",
        prompt_version="v9",
    )
    (row,) = table.to_pylist()
    assert row["auto_accepted"] is True and row["confidence"] < exact


def test_confidence_is_the_one_the_calibration_computes() -> None:
    rng = np.random.default_rng(0)
    matrix = rng.normal(size=(4, 8)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    embeddings = rng.normal(size=(20, 8)).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    rule = Policy(target=0.9, per_class=False, guarded=False, thresholds=(0.5,) * 4)
    ids = [f"i{k}" for k in range(20)]
    given = {
        "scene": semantics.LabelType(list("abcd"), matrix, 30.0, rule),
        "weather": semantics.LabelType(list("efgh"), matrix[::-1], 5.0, rule),
    }
    table = semantics.label_images(ids, embeddings, given, model_id="m", prompt_version="v")
    assert table["label_type"].to_pylist() == ["scene"] * 20 + ["weather"] * 20
    assert table["image_id"].to_pylist() == ids * 2
    expected = np.exp(temperature.log_probabilities(embeddings @ matrix.T, 30.0)).max(axis=1)
    confidence = np.array(table["confidence"].to_pylist()[:20])
    assert confidence == pytest.approx(expected, abs=1e-6)
    assert table["auto_accepted"].to_pylist()[:20] == (expected >= 0.5).tolist()


def test_inputs_that_do_not_fit_are_refused() -> None:
    matrix = np.eye(2, dtype=np.float32)
    rule = Policy(target=0.9, per_class=False, guarded=False, thresholds=(0.5, 0.5))
    one = {"weather": semantics.LabelType(["x", "y"], matrix, 1.0, rule)}
    kwargs = {"model_id": "m", "prompt_version": "v"}
    with pytest.raises(ValueError, match="one embedding per image"):
        semantics.label_images(["a"], matrix, one, **kwargs)
    with pytest.raises(ValueError, match="repeat"):
        semantics.label_images(["a", "a"], matrix, one, **kwargs)
    three = Policy(target=0.9, per_class=False, guarded=False, thresholds=(0.5,) * 3)
    with pytest.raises(ValueError, match="thresholds for other classes"):
        semantics.label_images(
            ["a", "b"], matrix, {"w": semantics.LabelType(["x", "y"], matrix, 1.0, three)}, **kwargs
        )
    with pytest.raises(ValueError, match="one class-matrix row per class"):
        semantics.label_images(
            ["a", "b"], matrix, {"w": semantics.LabelType(["x"], matrix, 1.0, rule)}, **kwargs
        )


# --- a small database whose every query result can be worked out by hand ---------------------


# --- settings --------------------------------------------------------------------------------


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "catalog.yaml"
    path.write_text(text)
    return path


def test_the_committed_settings_name_a_rule_chosen_on_an_open_role() -> None:
    rule = settings.load(REPO_ROOT / "configs/catalog.yaml").acceptance
    assert rule.chosen_on in ("dev", "probe_train")
    assert rule.as_dict() == {
        "chosen_on": rule.chosen_on,
        "target": rule.target,
        "rule": rule.rule,
    }


def test_settings_the_pipeline_is_not_written_for_are_refused(tmp_path: Path) -> None:
    good = "acceptance: {chosen_on: dev, target: 0.9, rule: per_class_guarded}\n"
    assert settings.load(write(tmp_path, good)).acceptance.target == 0.9
    with pytest.raises(ValueError, match="missing setting"):
        settings.load(write(tmp_path, "acceptance: {chosen_on: dev, target: 0.9}\n"))
    with pytest.raises(ValueError, match="missing setting"):
        settings.load(write(tmp_path, "acceptance: 3\n"))
    with pytest.raises(ValueError, match="nothing reads"):
        settings.load(write(tmp_path, good + "other: 1\n"))
    with pytest.raises(ValueError, match="nothing reads"):
        settings.load(
            write(
                tmp_path,
                "acceptance: {chosen_on: dev, target: 0.9, rule: per_class_guarded, more: 1}\n",
            )
        )
    with pytest.raises(ValueError, match="not on 'test'"):
        settings.load(
            write(tmp_path, "acceptance: {chosen_on: test, target: 0.9, rule: per_class_guarded}\n")
        )


def test_a_label_table_names_the_role_it_is_of() -> None:
    assert settings.BDD_SOURCE.format(role="dev") == "bdd100k/dev"


def test_default_time_of_day_policy_matches_the_reported_operating_point() -> None:
    config = settings.load(REPO_ROOT / "configs/catalog.yaml")
    assert config.for_label("timeofday") == settings.Acceptance("dev", 0.95, "per_class_guarded")
    for t in ("weather", "scene"):
        assert config.for_label(t) == settings.Acceptance("probe_train", 0.9, "per_class_guarded")


def test_override_cannot_use_test_thresholds_or_an_unknown_label(tmp_path: Path) -> None:
    good = "acceptance: {chosen_on: dev, target: 0.9, rule: per_class_guarded}\n"
    for key, role in (("scene", "test"), ("typo", "dev")):
        override = f"overrides:\n  {key}: {{chosen_on: {role}, target: 0.95, rule: per_class}}\n"
        with pytest.raises(ValueError):
            settings.load(write(tmp_path, good + override))
