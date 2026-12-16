import dataclasses
import importlib.util
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
import pyarrow as pa
import pytest
import yaml
from sklearn.metrics import f1_score

from dsm.data import splits
from dsm.embed.spec import ModelSpec
from dsm.label import selection, textstore, tuning
from dsm.label.evaluate import evaluate
from dsm.label.prompts import LABEL_TYPES, UNDEFINED, PromptSet, scoreable_classes
from tests.test_selection import DIM, PERFECT, PROMPTS, REFERENCE, TRUTH, build

REPO_ROOT = Path(__file__).resolve().parents[1]

SPEC = ModelSpec(name="Model-A", pretrained="tag", resize_mode="squash")
#: (label type, class) -> the axis the synthetic image embeddings of that class point along
AXIS = {(t, name): PROMPTS.prompts(t)[name][0] for t in LABEL_TYPES for name in PROMPTS.prompts(t)}
AXES = list(AXIS.values())


def variant(version: str, *, templates: Sequence[str] | None = None) -> PromptSet:
    """The baseline set under another version name, optionally with other templates."""
    update: dict[str, object] = {"version": version, "description": f"what {version} changes"}
    if templates is not None:
        update["templates"] = list(templates)
    return PROMPTS.model_copy(update=update)


def encoder(
    prompt_set: PromptSet, swaps: dict[str, dict[str, str]] | None = None
) -> Callable[[Sequence[str]], np.ndarray]:
    """A text encoder for ``prompt_set`` that puts every prompt of a class on that class's
    axis, or on the axis of another class where ``swaps`` says so (a wording that fails)."""
    lookup: dict[str, int] = {}
    for label_type in LABEL_TYPES:
        for name, prompts in prompt_set.prompts(label_type).items():
            target = (swaps or {}).get(label_type, {}).get(name, name)
            for prompt in prompts:
                lookup[prompt] = AXES.index(AXIS[label_type, target])
    return lambda texts: np.eye(DIM, dtype=np.float32)[[lookup[text] for text in texts]]


def score(
    tmp_path: Path,
    store_dir: Path,
    prompt_set: PromptSet,
    swaps: dict[str, dict[str, str]] | None = None,
) -> tuning.VersionResult:
    path = textstore.text_store_path(tmp_path / "text", SPEC.text_slug, prompt_set.version)
    textstore.write_text_store(path, prompt_set, SPEC.text_model_id, encoder(prompt_set, swaps))
    result = selection.evaluate_candidate(
        SPEC, store_dir, path, prompt_set, TRUTH, REFERENCE, n_resamples=20
    )
    return tuning.VersionResult(prompt_set, result)


#: A wording of the weather classes under which rainy images are read as snowy.
RAIN_AS_SNOW = {"weather": {"rainy": "snowy", "snowy": "rainy"}}


@pytest.fixture
def store_dir(tmp_path: Path) -> Path:
    return build(tmp_path, SPEC, PERFECT)


def test_a_wording_that_fails_one_label_type_only_moves_that_one(
    tmp_path: Path, store_dir: Path
) -> None:
    good = score(tmp_path, store_dir, variant("v0"))
    bad = score(tmp_path, store_dir, variant("v1"), RAIN_AS_SNOW)
    differences = selection.paired_differences(good.result, bad.result, n_resamples=100)
    assert list(differences) == [*LABEL_TYPES, selection.MEAN]
    weather = differences["weather"][0]
    assert (
        weather == good.result.results["weather"].macro_f1 - bad.result.results["weather"].macro_f1
    )
    assert weather > 0
    assert differences["timeofday"] == differences["scene"] == (0.0, 0.0, 0.0)
    assert differences[selection.MEAN][0] == pytest.approx(weather / 3)
    # The single-number form is the mean entry of the same computation.
    assert (
        selection.paired_difference(good.result, bad.result, n_resamples=100)
        == differences[selection.MEAN]
    )


def test_differences_refuse_results_with_other_label_types(tmp_path: Path, store_dir: Path) -> None:
    full = score(tmp_path, store_dir, variant("v0")).result
    partial = dataclasses.replace(
        full, results={t: r for t, r in full.results.items() if t != "scene"}
    )
    with pytest.raises(ValueError, match="different label types"):
        selection.paired_differences(full, partial, n_resamples=10)


def test_template_ensemble_of_a_class_is_scored_like_its_single_prompt(
    tmp_path: Path, store_dir: Path
) -> None:
    one = score(tmp_path, store_dir, variant("v0"))
    many = score(
        tmp_path, store_dir, variant("v1", templates=["a photo {}.", "a dashcam frame {}."])
    )
    # In this synthetic encoder all prompts of a class share one direction, so averaging
    # them must not change any prediction.
    for label_type in LABEL_TYPES:
        np.testing.assert_array_equal(
            one.result.results[label_type].predicted_index,
            many.result.results[label_type].predicted_index,
        )


def test_leader_is_the_highest_mean_macro_f1_and_the_earliest_on_a_tie(
    tmp_path: Path, store_dir: Path
) -> None:
    v0 = score(tmp_path, store_dir, variant("v0"), RAIN_AS_SNOW)
    v1 = score(tmp_path, store_dir, variant("v1"))
    v2 = score(tmp_path, store_dir, variant("v2"))
    assert v1.result.mean_macro_f1 == v2.result.mean_macro_f1 > v0.result.mean_macro_f1
    assert tuning.leader([v0, v1, v2]) is v1
    assert tuning.leader([v0, v2, v1]) is v2
    with pytest.raises(ValueError, match="no prompt version"):
        tuning.leader([])


def test_summary_lists_every_version_in_order_and_names_the_leader(
    tmp_path: Path, store_dir: Path
) -> None:
    versions = [
        score(tmp_path, store_dir, variant("v0"), RAIN_AS_SNOW),
        score(tmp_path, store_dir, variant("v1", templates=["a photo {}.", "a frame {}."])),
        score(tmp_path, store_dir, variant("v2"), RAIN_AS_SNOW),
    ]
    report = tuning.render_summary(versions, SPEC, "dev", n_resamples=50)
    assert report.index("| `v0` |") < report.index("| `v1` |") < report.index("| `v2` |")
    assert "picks the highest `mean`: `v1`" in report
    assert "| `v1` | 2 | 1 | 30 | what v1 changes |" in report
    assert "## Difference to the baseline `v0` (50 paired bootstrap resamples)" in report
    assert "## How far ahead is `v1`?" in report
    assert "read labels of the `dev` and `probe_train` roles only" in report
    assert "open_clip:Model-A/tag@squash" in report
    # v2 predicts exactly what the baseline predicts: every difference is zero, unmarked.
    assert "| `v2` | +0.00 (+0.00 to +0.00) | +0.00 (+0.00 to +0.00) |" in report
    # Per-class table: one column per version, one row per class of each label type.
    assert "| class | images | `v0` | `v1` | `v2` |" in report
    assert "| rainy | 1 | 0.00 | 100.00 | 0.00 |" in report


def test_interval_that_excludes_zero_is_marked() -> None:
    assert tuning._interval((0.02, 0.01, 0.03)).endswith(" *")
    assert tuning._interval((-0.02, -0.03, -0.01)).endswith(" *")
    assert tuning._interval((0.02, -0.01, 0.03)) == "+2.00 (-1.00 to +3.00)"
    assert not tuning._interval((0.0, 0.0, 0.0)).endswith("*")


def test_metrics_payload_holds_plain_numbers_per_version(tmp_path: Path, store_dir: Path) -> None:
    versions = [
        score(tmp_path, store_dir, variant("v0"), RAIN_AS_SNOW),
        score(tmp_path, store_dir, variant("v1")),
    ]
    payload = tuning.metrics_payload(versions)
    assert json.loads(json.dumps(payload)) == payload
    assert list(payload) == ["v0", "v1"]
    assert payload["v1"]["mean_macro_f1"] == 1.0
    assert payload["v0"]["mean_macro_f1"] == round(versions[0].result.mean_macro_f1, 6)
    assert payload["v1"]["weather"] == {
        "macro_f1": 1.0,
        "accuracy": 1.0,
        "balanced_accuracy": 1.0,
    }
    assert set(payload["v0"]) == {"mean_macro_f1", "mean_accuracy", *LABEL_TYPES}


def test_version_report_shows_the_prompts_and_every_label_type(
    tmp_path: Path, store_dir: Path
) -> None:
    version = score(
        tmp_path, store_dir, variant("v7", templates=["a photo {}.", "a dashcam frame {}."])
    )
    report = tuning.render_version(version, SPEC, "dev")
    assert report.startswith("# Prompt set `v7`\n\nwhat v7 changes\n")
    assert "- `a dashcam frame {}.`" in report
    assert "| night | at night |" in report
    assert "Mean macro F1 over the label types: 100.00%" in report
    for label_type in LABEL_TYPES:
        assert f"### `{label_type}`" in report


def test_differences_refuse_other_truth_and_accept_another_key_order(
    tmp_path: Path, store_dir: Path
) -> None:
    a = score(tmp_path, store_dir, variant("v0")).result
    b = score(tmp_path, store_dir, variant("v1"), RAIN_AS_SNOW).result
    expected = selection.paired_differences(a, b, n_resamples=50)
    # The same results held in another key order are the same comparison.
    reordered = dataclasses.replace(b, results=dict(reversed(list(b.results.items()))))
    assert selection.paired_differences(a, reordered, n_resamples=50) == expected
    # The same images and predictions scored against other labels are not.
    weather = b.results["weather"]
    other_truth = weather.truth_index.copy()
    other_truth[0] = -1 if other_truth[0] >= 0 else 0
    relabeled = dataclasses.replace(
        b, results=b.results | {"weather": dataclasses.replace(weather, truth_index=other_truth)}
    )
    with pytest.raises(ValueError, match="weather: .*different truth"):
        selection.paired_differences(a, relabeled, n_resamples=10)
    fewer_classes = dataclasses.replace(weather, classes=weather.classes[:-1])
    with pytest.raises(ValueError, match="weather: .*different classes"):
        selection.paired_differences(
            a, dataclasses.replace(b, results=b.results | {"weather": fewer_classes})
        )


def synthetic_result(seed: int, flip: dict[str, float]) -> selection.CandidateResult:
    """Results on 60 images whose labels, undefined ones included, come from one seed; the
    predictions are the truth with a share ``flip[label_type]`` of them replaced."""
    truth_rng = np.random.default_rng(7)  # the same truth for every candidate
    rng = np.random.default_rng(seed)
    results = {}
    for label_type in LABEL_TYPES:
        classes = list(scoreable_classes(label_type))
        truth = [
            UNDEFINED if truth_rng.random() < 0.2 else classes[truth_rng.integers(len(classes))]
            for _ in range(60)
        ]
        predicted = np.array(
            [classes.index(t) if t != UNDEFINED else 0 for t in truth], dtype=np.int64
        )
        wrong = rng.random(60) < flip[label_type]
        predicted[wrong] = rng.integers(len(classes), size=int(wrong.sum()))
        results[label_type] = evaluate(
            label_type, classes, np.eye(len(classes))[predicted], truth, classes, n_resamples=5
        )
    spec = ModelSpec(name="Synthetic", pretrained="tag", resize_mode="squash")
    return selection.CandidateResult(
        spec, 4, results, "same-ids", selection.RunFacts(None, None, ())
    )


def test_intervals_match_a_direct_row_resampling_with_another_library() -> None:
    a = synthetic_result(1, {"weather": 0.1, "timeofday": 0.3, "scene": 0.2})
    b = synthetic_result(2, {"weather": 0.4, "timeofday": 0.1, "scene": 0.2})

    def macro_f1(result: object, rows: np.ndarray) -> float:
        truth = result.truth_index[rows]  # type: ignore[attr-defined]
        keep = truth >= 0
        return float(
            f1_score(
                truth[keep],
                result.predicted_index[rows][keep],  # type: ignore[attr-defined]
                labels=np.unique(truth[keep]),
                average="macro",
                zero_division=0,
            )
        )

    # The same rows are drawn for both sides and for all label types in one round, so the
    # mean keeps whatever the label types have in common within a resample.
    rng = np.random.default_rng(0)
    rounds = []
    for _ in range(200):
        rows = rng.integers(0, 60, size=60)
        per_type = [
            macro_f1(a.results[t], rows) - macro_f1(b.results[t], rows) for t in LABEL_TYPES
        ]
        rounds.append([*per_type, float(np.mean(per_type))])
    low, high = np.quantile(np.array(rounds), [0.025, 0.975], axis=0)
    differences = selection.paired_differences(a, b, n_resamples=200)
    for k, key in enumerate([*LABEL_TYPES, selection.MEAN]):
        assert differences[key][1:] == pytest.approx((low[k], high[k]), abs=1e-12), key
    assert differences[selection.MEAN][0] == pytest.approx(
        a.mean_macro_f1 - b.mean_macro_f1, abs=1e-12
    )
    # Two label types moved in opposite directions; the mean interval is not that of either.
    assert differences["weather"][0] > 0 > differences["timeofday"][0]


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def tuning_run(
    tmp_path: Path, store_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Callable[[str], list[str]], list[tuple[str, str, dict[str, object]]]]:
    """Everything scripts/tune_prompts.py reads, built in ``tmp_path``: two versions, of
    which v0 is the better one. Returns a function that writes the labeling config with a
    given freeze and gives the command line, and the list of label reads that were made."""
    for prompt_set, swaps in ((variant("v0"), None), (variant("v1"), RAIN_AS_SNOW)):
        path = textstore.text_store_path(tmp_path / "text", SPEC.text_slug, prompt_set.version)
        textstore.write_text_store(path, prompt_set, SPEC.text_model_id, encoder(prompt_set, swaps))
        (tmp_path / "prompts").mkdir(exist_ok=True)
        (tmp_path / "prompts" / f"{prompt_set.version}.yaml").write_text(
            yaml.safe_dump(prompt_set.model_dump())
        )
    reads: list[tuple[str, str, dict[str, object]]] = []

    def fake_load_labels(kind: str, role: str, **kwargs: object) -> pa.Table:
        reads.append((kind, role, kwargs))
        if role == "dev":
            ids = sorted(TRUTH["weather"])
            return pa.table(
                {"image_id": ids} | {t: [TRUTH[t][i] for i in ids] for t in LABEL_TYPES}
            )
        return pa.table({t: REFERENCE[t] for t in LABEL_TYPES})

    monkeypatch.setattr(splits, "load_labels", fake_load_labels)

    def command(frozen: str) -> list[str]:
        config = {
            "tuned_on": SPEC.model_dump(),
            "prompt_versions": ["v0", "v1"],
            "frozen_prompts": frozen,
        }
        (tmp_path / "labeling.yaml").write_text(yaml.safe_dump(config))
        return [
            *("--labeling", str(tmp_path / "labeling.yaml")),
            *("--prompts-dir", str(tmp_path / "prompts")),
            *("--embeddings-root", str(tmp_path / "embeddings")),
            *("--text-root", str(tmp_path / "text")),
            *("--report", str(tmp_path / "out" / "summary.md")),
            *("--details-dir", str(tmp_path / "out" / "details")),
            *("--metrics", str(tmp_path / "elsewhere" / "nested" / "metrics.json")),
        ]

    return command, reads


def test_tuning_script_reads_open_roles_only_and_keeps_unrelated_files(
    tmp_path: Path,
    tuning_run: tuple[Callable[[str], list[str]], list[tuple[str, str, dict[str, object]]]],
) -> None:
    command, reads = tuning_run
    details = tmp_path / "out" / "details"
    details.mkdir(parents=True)
    (details / "notes.md").write_text("# kept: not written by the script\n")
    (details / "v7.md").write_text("# Prompt set `v7`\n\nleft over from a version off the list\n")
    (tmp_path / "out" / "other_report.md").write_text("another report\n")

    load_script("tune_prompts").main(command("v0"))

    # Dev labels to score, training-pool labels for the majority baseline, and no unlock.
    assert reads == [("image_labels", "dev", {}), ("image_labels", "probe_train", {})]
    assert sorted(p.name for p in details.iterdir()) == ["notes.md", "v0.md", "v1.md"]
    assert (tmp_path / "out" / "other_report.md").read_text() == "another report\n"
    assert "picks the highest `mean`: `v0`" in (tmp_path / "out" / "summary.md").read_text()
    metrics = json.loads((tmp_path / "elsewhere" / "nested" / "metrics.json").read_text())
    assert metrics["v0"]["mean_macro_f1"] > metrics["v1"]["mean_macro_f1"]


def test_tuning_script_refuses_a_freeze_the_rule_does_not_pick(
    tmp_path: Path,
    tuning_run: tuple[Callable[[str], list[str]], list[tuple[str, str, dict[str, object]]]],
) -> None:
    command, _ = tuning_run
    with pytest.raises(SystemExit, match="freezes 'v1', but the rule picks 'v0'"):
        load_script("tune_prompts").main(command("v1"))
    assert not (tmp_path / "out").exists() and not (tmp_path / "elsewhere").exists()
