import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import yaml

from dsm.embed import store
from dsm.embed.spec import ModelSpec
from dsm.label import selection, textstore
from dsm.label.prompts import LABEL_TYPES, PromptSet, scoreable_classes

REPO_ROOT = Path(__file__).resolve().parents[1]
PROMPTS = PromptSet.model_validate(
    yaml.safe_load((REPO_ROOT / "configs/prompts/v0.yaml").read_text())
)
ALL_PROMPTS = [p for t in LABEL_TYPES for ps in PROMPTS.prompts(t).values() for p in ps]
DIM = len(ALL_PROMPTS)


def one_hot_text_encoder(texts: Sequence[str]) -> np.ndarray:
    """Every prompt gets its own axis, so an image can be built to match exactly one."""
    return np.eye(DIM, dtype=np.float32)[[ALL_PROMPTS.index(t) for t in texts]]


def image_for(weather: str, timeofday: str, scene: str) -> np.ndarray:
    """An embedding that is most similar to the prompts of the given three classes."""
    vector = np.zeros(DIM, dtype=np.float32)
    for label_type, name in zip(LABEL_TYPES, (weather, timeofday, scene), strict=True):
        vector[ALL_PROMPTS.index(PROMPTS.prompts(label_type)[name][0])] = 1.0
    return vector / np.linalg.norm(vector)


def build(tmp_path: Path, spec: ModelSpec, predicted: dict[str, tuple[str, str, str]]) -> Path:
    store_dir = tmp_path / "embeddings" / spec.slug / "dev"
    ids = sorted(predicted)
    store.init_store(store_dir, store.store_meta(spec.model_id, DIM, ids, 2))
    for index, shard_ids in enumerate(store.plan_shards(ids, 2)):
        rows = np.stack([image_for(*predicted[i]) for i in shard_ids])
        store.write_shard(store_dir, index, shard_ids, rows)
    store.finalize(store_dir)
    return store_dir


TRUTH_ROWS = {
    "a": ("clear", "daytime", "highway"),
    "b": ("rainy", "night", "city street"),
    "c": ("undefined", "night", "tunnel"),
    "d": ("foggy", "dawn/dusk", "undefined"),
}
TRUTH = {
    t: {image_id: row[k] for image_id, row in TRUTH_ROWS.items()} for k, t in enumerate(LABEL_TYPES)
}
#: Predictions that agree with the truth wherever the truth is defined.
PERFECT = dict(TRUTH_ROWS) | {
    "c": ("clear", "night", "tunnel"),
    "d": ("foggy", "dawn/dusk", "highway"),
}
REFERENCE = {"weather": ["clear"] * 3, "timeofday": ["night"] * 3, "scene": ["highway"] * 3}


def text_path(tmp_path: Path, spec: ModelSpec) -> Path:
    path = textstore.text_store_path(tmp_path / "text", spec.text_slug, "v0")
    textstore.write_text_store(path, PROMPTS, spec.text_model_id, one_hot_text_encoder)
    return path


def test_candidate_is_scored_per_label_type_with_undefined_excluded(tmp_path: Path) -> None:
    spec = ModelSpec(name="Model-A", pretrained="tag", resize_mode="squash")
    # "c" has undefined weather and "d" an undefined scene: whatever is predicted there
    # is not scored.
    predicted = PERFECT | {"b": ("snowy", "night", "city street")}  # weather of "b" is wrong
    store_dir = build(tmp_path, spec, predicted)
    result = selection.evaluate_candidate(
        spec, store_dir, text_path(tmp_path, spec), PROMPTS, TRUTH, REFERENCE, n_resamples=50
    )
    assert result.dim == DIM
    weather, timeofday, scene = (result.results[t] for t in LABEL_TYPES)
    assert (weather.n_scored, weather.n_undefined) == (3, 1)
    assert weather.accuracy == 2 / 3
    assert (timeofday.n_scored, timeofday.accuracy) == (4, 1.0)
    assert (scene.n_scored, scene.n_undefined, scene.accuracy) == (3, 1, 1.0)
    assert result.mean_accuracy == (2 / 3 + 1 + 1) / 3
    assert result.images_per_second is None  # no run record next to this synthetic store


def test_store_of_another_model_or_other_images_is_not_scored(tmp_path: Path) -> None:
    spec = ModelSpec(name="Model-A", pretrained="tag", resize_mode="squash")
    other = spec.model_copy(update={"resize_mode": "longest"})
    store_dir = build(tmp_path, spec, PERFECT)
    texts = text_path(tmp_path, spec)
    with pytest.raises(store.StoreMismatchError, match="not of open_clip:Model-A/tag@longest"):
        selection.evaluate_candidate(other, store_dir, texts, PROMPTS, TRUTH, REFERENCE)
    truth = {t: values | {"e": "clear"} for t, values in TRUTH.items()}
    with pytest.raises(store.StoreMismatchError, match="exactly the images"):
        selection.evaluate_candidate(spec, store_dir, texts, PROMPTS, truth, REFERENCE)


def test_text_embeddings_are_shared_across_resize_modes() -> None:
    a = ModelSpec(name="ViT-L-14", pretrained="openai", resize_mode="shortest")
    b = ModelSpec(name="ViT-L-14", pretrained="openai", resize_mode="longest")
    assert a.text_slug == b.text_slug == "ViT-L-14--openai"
    assert a.slug != b.slug


def test_recorded_run_uses_only_a_run_that_encoded_everything(tmp_path: Path) -> None:
    def line(encoded: int, rate: float | None) -> str:
        stats = {"n_images": 100, "images_encoded": encoded, "images_per_second": rate}
        return json.dumps({"event": "end", "run": {"gpu": {"name": "GPU-X"}}, "stats": stats})

    ids = sorted(PERFECT)
    meta = store.store_meta("fake:model", DIM, ids, 2, {"precision": "fp16"})
    store.init_store(tmp_path, meta)
    assert selection.recorded_run(tmp_path) == selection.RunFacts(None, "fp16", ())
    (tmp_path / "runs.jsonl").write_text(line(40, 500.0) + "\n" + line(60, 480.0) + "\n")
    # Filled over two runs: there is no clean number, and none is invented. The GPU is
    # still known.
    assert selection.recorded_run(tmp_path) == selection.RunFacts(None, "fp16", ("GPU-X",))
    # A run that was interrupted, on another machine: its GPU touched the store too.
    started = json.dumps({"event": "start", "run": {"gpu": {"name": "GPU-A"}}})
    (tmp_path / "runs.jsonl").write_text(
        started + "\n" + line(100, 250.0) + "\n" + line(0, None) + "\n"
    )
    assert selection.recorded_run(tmp_path) == selection.RunFacts(250.0, "fp16", ("GPU-A", "GPU-X"))


def candidate(
    tmp_path: Path, name: str, predicted: dict[str, tuple[str, str, str]]
) -> selection.CandidateResult:
    spec = ModelSpec(name=name, pretrained="tag", resize_mode="squash")
    return selection.evaluate_candidate(
        spec,
        build(tmp_path, spec, predicted),
        text_path(tmp_path, spec),
        PROMPTS,
        TRUTH,
        REFERENCE,
        n_resamples=20,
    )


def test_paired_difference_is_zero_for_identical_predictions(tmp_path: Path) -> None:
    a = candidate(tmp_path, "Same-A", PERFECT)
    b = candidate(tmp_path, "Same-B", PERFECT)
    assert selection.paired_difference(a, b, n_resamples=50) == (0.0, 0.0, 0.0)


def test_paired_difference_has_the_sign_of_the_better_candidate(tmp_path: Path) -> None:
    wrong = {i: ("snowy", "daytime", "gas stations") for i in TRUTH_ROWS}
    good = candidate(tmp_path, "Good", PERFECT)
    bad = candidate(tmp_path, "Bad", wrong)
    point, low, high = selection.paired_difference(good, bad, n_resamples=200)
    assert point == good.mean_macro_f1 - bad.mean_macro_f1 > 0
    assert 0 < low <= point <= high
    flipped = selection.paired_difference(bad, good, n_resamples=200)
    # Same seed, same resampled images: the interval is mirrored exactly.
    assert flipped == (-point, -high, -low)


def test_paired_difference_refuses_candidates_scored_on_different_images(tmp_path: Path) -> None:
    a = candidate(tmp_path, "Four", PERFECT)

    # Same number of images, but one of them is a different image: pairing row by row
    # would compare image "d" on one side with image "e" on the other.
    def renamed(mapping: dict) -> dict:  # type: ignore[type-arg]
        return {("e" if key == "d" else key): value for key, value in mapping.items()}

    spec = ModelSpec(name="Other-Four", pretrained="tag", resize_mode="squash")
    b = selection.evaluate_candidate(
        spec,
        build(tmp_path, spec, renamed(PERFECT)),
        text_path(tmp_path, spec),
        PROMPTS,
        {t: renamed(values) for t, values in TRUTH.items()},
        REFERENCE,
        n_resamples=20,
    )
    assert len(a.results["weather"].truth_index) == len(b.results["weather"].truth_index)
    with pytest.raises(ValueError, match="different images"):
        selection.paired_difference(a, b, n_resamples=10)


def test_text_embeddings_of_another_model_are_not_scored(tmp_path: Path) -> None:
    spec = ModelSpec(name="Model-A", pretrained="tag", resize_mode="squash")
    other = ModelSpec(name="Model-B", pretrained="tag", resize_mode="squash")
    store_dir = build(tmp_path, spec, PERFECT)
    # Same dimension, same prompts, same version: the file of the other model would
    # multiply with these image embeddings without any error.
    with pytest.raises(ValueError, match="not of 'open_clip:Model-A/tag'"):
        selection.evaluate_candidate(
            spec, store_dir, text_path(tmp_path, other), PROMPTS, TRUTH, REFERENCE
        )


def test_report_ranks_by_mean_macro_f1_and_states_its_conditions(tmp_path: Path) -> None:
    good = ModelSpec(name="Good", pretrained="tag", resize_mode="squash")
    bad = ModelSpec(name="Bad", pretrained="tag", resize_mode="shortest")
    wrong = {i: ("snowy", "daytime", "gas stations") for i in TRUTH_ROWS}
    results = [
        selection.evaluate_candidate(
            spec,
            build(tmp_path, spec, predicted),
            text_path(tmp_path, spec),
            PROMPTS,
            TRUTH,
            REFERENCE,
            n_resamples=50,
        )
        for spec, predicted in ((bad, wrong), (good, PERFECT))
    ]
    report = selection.render(results, PROMPTS, "dev")
    assert report.index("| Good (tag) |") < report.index("| Bad (tag) |")
    assert "| Good (tag) | squash | 15 | 100.00 | 100.00 | 100.00 | 100.00 | n/a |" in report
    assert "`dev` role (4 images)" in report and "`dev` and `probe_train` roles only" in report
    assert "`weather` 33.33% (always `clear`)" in report
    assert set(scoreable_classes("weather")) >= {"clear", "foggy"}
    assert "| Bad (tag) | shortest |" in report and "| yes |" in report
    assert "not corrected for making 1 comparisons" in report
    # Conditions are read from what was recorded, not asserted by the report text.
    assert "prompt set `v0`: one prompt per class" in report
    assert "Recorded precision: not recorded." in report
    assert "GPUs named by any run that touched these stores: not recorded." in report
    two_templates = PROMPTS.model_copy(update={"templates": ["a {}.", "the {}."]})
    assert selection._describe_prompts(two_templates) == "2 prompts per class, averaged"
