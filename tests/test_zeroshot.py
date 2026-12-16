import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import yaml

from dsm.label import evaluate, textstore, zeroshot
from dsm.label.prompts import PromptSet, load_prompt_set, scoreable_classes

REPO_ROOT = Path(__file__).resolve().parents[1]
DIM = 8


def fake_text_encoder(texts: Sequence[str]) -> np.ndarray:
    """A unit vector per text that depends only on the text."""
    rows = []
    for text in texts:
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:4]))
        row = rng.normal(size=DIM)
        rows.append(row / np.linalg.norm(row))
    return np.asarray(rows, dtype=np.float32)


def prompt_set(**overrides: object) -> PromptSet:
    raw = yaml.safe_load((REPO_ROOT / "configs/prompts/v0.yaml").read_text())
    return PromptSet.model_validate(raw | overrides)


def test_committed_prompt_sets_are_valid() -> None:
    for path in sorted((REPO_ROOT / "configs/prompts").glob("*.yaml")):
        loaded = load_prompt_set(path)
        assert loaded.version == path.stem
        for label_type in loaded.label_types:
            assert tuple(loaded.prompts(label_type)) == scoreable_classes(label_type)


def test_every_configured_prompt_version_has_a_file_and_the_reverse() -> None:
    config = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    versions = config["prompt_versions"]
    files = {path.stem for path in (REPO_ROOT / "configs/prompts").glob("*.yaml")}
    # A file that is not listed would never be scored; a listed version without a file
    # would fail in the pipeline instead of here.
    assert set(versions) == files
    assert len(set(versions)) == len(versions)
    assert versions[0] == "v0"


def test_each_early_version_changes_one_thing() -> None:
    v0, v1, v2, v3 = (
        load_prompt_set(REPO_ROOT / f"configs/prompts/{v}.yaml") for v in ("v0", "v1", "v2", "v3")
    )
    assert v1.label_types == v0.label_types and len(v1.templates) > len(v0.templates)
    assert v2.templates == v0.templates and v2.label_types != v0.label_types
    assert v3.templates == v1.templates
    for label_type, classes in v3.label_types.items():
        for name, phrases in classes.items():
            assert phrases == [*v0.label_types[label_type][name], *v2.label_types[label_type][name]]
    assert all(v.description for v in (v0, v1, v2, v3))


def test_the_number_of_prompt_versions_stays_within_the_stated_cap() -> None:
    config = yaml.safe_load((REPO_ROOT / "configs/labeling.yaml").read_text())
    assert len(config["prompt_versions"]) <= 6


def test_v4_only_removes_phrases_from_v3() -> None:
    v3, v4 = (load_prompt_set(REPO_ROOT / f"configs/prompts/{v}.yaml") for v in ("v3", "v4"))
    assert v4.templates == v3.templates
    shortened = set()
    for label_type, classes in v4.label_types.items():
        for name, phrases in classes.items():
            before = v3.label_types[label_type][name]
            assert phrases in (before, before[:1])
            if phrases != before:
                shortened.add((label_type, name))
    # The classes whose F1 on dev was lower in v2 than in v0 (reports/prompt_tuning.md).
    assert shortened == {
        ("weather", "clear"),
        ("weather", "rainy"),
        ("weather", "foggy"),
        ("timeofday", "daytime"),
        ("timeofday", "night"),
        ("scene", "city street"),
        ("scene", "parking lot"),
        ("scene", "gas stations"),
    }


def test_v5_is_assembled_from_v3_and_v4() -> None:
    v3, v4, v5 = (
        load_prompt_set(REPO_ROOT / f"configs/prompts/{v}.yaml") for v in ("v3", "v4", "v5")
    )
    assert v5.templates == v3.templates
    assert v5.label_types["timeofday"] == v3.label_types["timeofday"]
    assert v5.label_types["scene"] == v4.label_types["scene"]
    weather = dict(v3.label_types["weather"])
    weather["foggy"] = weather["foggy"][:1]
    assert v5.label_types["weather"] == weather


def test_prompts_are_templates_times_phrases() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs/prompts/v0.yaml").read_text())
    raw["templates"] = ["a photo {}.", "a dashcam frame {}."]
    raw["label_types"]["timeofday"]["night"] = ["at night", "after dark"]
    prompts = PromptSet.model_validate(raw).prompts("timeofday")
    assert list(prompts) == ["daytime", "night", "dawn/dusk"]
    assert prompts["night"] == [
        "a photo at night.",
        "a photo after dark.",
        "a dashcam frame at night.",
        "a dashcam frame after dark.",
    ]
    assert "undefined" not in prompts


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda raw: raw.update(templates=["no slot"]), "exactly one"),
        (lambda raw: raw.update(templates=["{} and {}"]), "exactly one"),
        (lambda raw: raw["label_types"].pop("scene"), "label types must be exactly"),
        (lambda raw: raw["label_types"]["weather"].pop("foggy"), "classes must be exactly"),
        (
            lambda raw: raw["label_types"]["weather"].update(undefined=["unknown"]),
            "classes must be",
        ),
        (lambda raw: raw["label_types"]["weather"].update(foggy=[]), "at least one"),
        (lambda raw: raw["label_types"]["weather"].update(foggy=["fog", "fog"]), "duplicate"),
        (lambda raw: raw.update(extra_field=1), "extra"),
    ],
)
def test_invalid_prompt_sets_are_rejected(mutate: object, message: str) -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs/prompts/v0.yaml").read_text())
    mutate(raw)  # type: ignore[operator]
    with pytest.raises(ValueError, match=message):
        PromptSet.model_validate(raw)


def test_ensemble_averages_then_renormalises() -> None:
    a = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    np.testing.assert_allclose(zeroshot.ensemble(a), [2**-0.5, 2**-0.5], atol=1e-6)
    np.testing.assert_allclose(zeroshot.ensemble(a[:1]), [1.0, 0.0])
    with pytest.raises(ValueError, match="cancel out"):
        zeroshot.ensemble(np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError, match="non-empty"):
        zeroshot.ensemble(np.zeros((0, 2), dtype=np.float32))


def test_prediction_is_the_most_similar_class() -> None:
    classes = np.eye(3, dtype=np.float32)
    images = np.array([[0.9, 0.1, 0.0], [0.1, 0.2, 0.97], [0.5, 0.5, 0.0]], dtype=np.float32)
    scores = zeroshot.similarities(images, classes)
    assert zeroshot.predict(scores).tolist() == [0, 2, 0]  # the tie goes to the lower index
    probs = zeroshot.probabilities(scores, scale=10.0)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0)
    assert zeroshot.predict(probs).tolist() == [0, 2, 0]  # scaling never changes the ranking
    sharper = zeroshot.probabilities(scores, scale=100.0)
    assert sharper[0, 0] > probs[0, 0]
    assert np.isfinite(zeroshot.probabilities(scores * 1e4, scale=100.0)).all()


def test_text_store_round_trip_and_version_check(tmp_path: Path) -> None:
    prompts = prompt_set()
    path = textstore.text_store_path(tmp_path, "model-x", prompts.version)
    assert textstore.write_text_store(path, prompts, "model-x", fake_text_encoder) == 15
    classes, matrix = textstore.read_class_matrix(path, prompts, "weather", "model-x")
    assert classes == list(scoreable_classes("weather")) and matrix.shape == (6, DIM)
    direct_classes, direct = zeroshot.class_matrix(prompts.prompts("weather"), fake_text_encoder)
    assert direct_classes == classes
    np.testing.assert_allclose(matrix, direct, atol=1e-6)
    with pytest.raises(ValueError, match="holds prompt version 'v0'"):
        textstore.read_class_matrix(path, prompt_set(version="v9"), "weather", "model-x")
    # Another model's text embeddings can have the same dimension; only the record tells.
    with pytest.raises(ValueError, match="text embeddings of 'model-x', not of 'model-y'"):
        textstore.read_class_matrix(path, prompts, "weather", "model-y")
    assert not list(tmp_path.rglob("*.tmp"))


def test_evaluate_excludes_undefined_and_reports_the_baseline() -> None:
    classes = ["daytime", "night", "dawn/dusk"]
    truth = ["daytime", "night", "undefined", "night", "dawn/dusk", "undefined", "night"]
    predicted = ["daytime", "night", "night", "daytime", "dawn/dusk", "daytime", "night"]
    scores = np.eye(3, dtype=np.float32)[[classes.index(p) for p in predicted]]
    result = evaluate.evaluate(
        "timeofday",
        classes,
        scores,
        truth,
        reference_truth=["daytime"] * 5 + ["night"] * 2 + ["undefined"] * 9,
        n_resamples=200,
    )
    assert (result.n_images, result.n_undefined, result.n_scored) == (7, 2, 5)
    assert result.confusion.tolist() == [[1, 0, 0], [1, 2, 0], [0, 0, 1]]
    assert result.accuracy == pytest.approx(4 / 5)
    # The baseline class comes from the reference labels ("daytime"), ignoring "undefined",
    # even though "night" is the most frequent class in the evaluated images.
    assert result.majority_class == "daytime"
    assert result.majority_accuracy == pytest.approx(1 / 5)
    assert result.accuracy_ci[0] <= result.accuracy <= result.accuracy_ci[1]

    report = evaluate.render_result(result)
    assert "5 images scored; 2 of 7 have the ground truth `undefined`" in report
    assert "| accuracy | 80.00 |" in report
    assert "| night | 3 | 100.00 | 66.67 | 80.00 |" in report
    assert "| night | 1 | 2 | 0 |" in report

    with pytest.raises(ValueError, match="scores have shape"):
        evaluate.evaluate("timeofday", classes, scores[:3], truth, truth)


def test_non_finite_prompt_embeddings_are_refused(tmp_path: Path) -> None:
    bad = np.array([[np.nan, 0.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="NaN or infinity"):
        zeroshot.ensemble(bad)

    def broken_encoder(texts: Sequence[str]) -> np.ndarray:
        rows = fake_text_encoder(texts).copy()
        rows[3, 0] = np.inf
        return rows

    path = tmp_path / "t.parquet"
    with pytest.raises(ValueError, match="NaN or infinity"):
        textstore.write_text_store(path, prompt_set(), "model-x", broken_encoder)
    assert not path.exists()


def test_prompt_file_must_be_named_after_its_version(tmp_path: Path) -> None:
    source = (REPO_ROOT / "configs/prompts/v0.yaml").read_text()
    (tmp_path / "v0.yaml").write_text(source)
    assert load_prompt_set(tmp_path / "v0.yaml").version == "v0"
    # A copy that still declares the version of its source would be stored under that
    # version and overwrite the embeddings of the other set.
    (tmp_path / "v9.yaml").write_text(source)
    with pytest.raises(ValueError, match="declares version 'v0', expected 'v9'"):
        load_prompt_set(tmp_path / "v9.yaml")


def test_text_store_of_another_encoding_revision_is_refused(tmp_path: Path) -> None:
    import pyarrow.parquet as pq

    prompts = prompt_set()
    path = textstore.text_store_path(tmp_path, "model-x", prompts.version)
    textstore.write_text_store(path, prompts, "model-x", fake_text_encoder)
    table = pq.read_table(path)
    assert table.schema.metadata[b"encoding_revision"] == textstore.ENCODING_REVISION.encode()
    # A file from before prompts were encoded one by one records no revision at all.
    metadata = {k: v for k, v in table.schema.metadata.items() if k != b"encoding_revision"}
    pq.write_table(table.replace_schema_metadata(metadata), path)
    with pytest.raises(ValueError, match="encoding revision 'none'"):
        textstore.read_class_matrix(path, prompts, "weather", "model-x")
