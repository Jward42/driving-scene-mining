"""The label tables of the open roles against the records of the triage step.

Needs the tables written by ``dvc repro scene_labels`` and what they were built from.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import yaml

from dsm.calib import inputs, temperature
from dsm.catalog import settings
from dsm.data import splits
from dsm.embed.spec import ModelSpec
from dsm.final import frozen
from dsm.label import textstore
from dsm.label.prompts import LABEL_TYPES, UNDEFINED, load_prompt_set, scoreable_classes
from dsm.label.zeroshot import predict

REPO_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.data


def rows(path: str) -> list[dict]:
    return pq.read_table(REPO_ROOT / path).to_pylist()


def test_time_of_day_uses_the_published_thresholds() -> None:
    published = json.loads((REPO_ROOT / "reports/final_test.json").read_text())
    rules = published["labels"]["timeofday"]["triage"]["chosen_on"]["dev"]
    rule = next(r for r in rules if r["target"] == 0.95 and r["rule"] == "per_class_guarded")
    for role in splits.OPEN_ROLES:
        path = REPO_ROOT / f"artifacts/semantics/bdd100k-{role}.parquet"
        metadata = pq.read_schema(path).metadata
        assert json.loads(metadata[b"acceptance"])["timeofday"] == {
            "chosen_on": "dev",
            "rule": rule["rule"],
            "target": rule["target"],
        }
        values = json.loads(metadata[b"thresholds"])["timeofday"]
        assert dict(zip(scoreable_classes("timeofday"), values, strict=True)) == rule["thresholds"]


def truth_of(role: str) -> dict[str, dict]:
    """The ground truth of an open role, by image, read the way every step reads it: the
    loader refuses the test role, whatever a record or a file name asks for."""
    assert role in splits.OPEN_ROLES, role
    table = splits.load_labels(
        "image_labels",
        role,
        artifact_dir=REPO_ROOT / splits.DEFAULT_ARTIFACT_DIR,
        manifest_path=REPO_ROOT / splits.DEFAULT_MANIFEST_PATH,
    )
    return {row["image_id"]: row for row in table.to_pylist()}


def test_accepted_labels_are_the_ones_the_triage_record_counts() -> None:
    """Among images with a defined ground truth, the rule accepts in the label tables what
    its own record says it accepts on each open role."""
    config = settings.load(REPO_ROOT / "configs/catalog.yaml")
    paths = {"dev": "reports/triage.json", "probe_train": "reports/triage_pool.json"}
    for role in splits.OPEN_ROLES:
        truth = truth_of(role)
        accepted: Counter[str] = Counter()
        offered: Counter[str] = Counter()
        for row in rows(f"artifacts/semantics/bdd100k-{role}.parquet"):
            if truth[row["image_id"]][row["label_type"]] != UNDEFINED:
                offered[row["label_type"]] += 1
                accepted[row["label_type"]] += row["auto_accepted"]
        for label_type in LABEL_TYPES:
            rule = config.for_label(label_type)
            record = json.loads((REPO_ROOT / paths[rule.chosen_on]).read_text())
            assert record["fit_role"] == rule.chosen_on
            assert {record["fit_role"], record["check_role"]} == set(splits.OPEN_ROLES)
            side = "fit" if role == record["fit_role"] else "check"
            recorded = next(
                r[side]
                for r in record[label_type]["rules"]
                if (r["target"], r["rule"]) == (rule.target, rule.rule)
            )
            assert (offered[label_type], accepted[label_type]) == (
                recorded["n"],
                recorded["accepted"],
            ), (role, label_type)


def test_a_label_and_its_acceptance_do_not_depend_on_what_else_is_scored_with_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The triage step scores, per label type, only the images whose ground truth is
    defined; the label tables score every image of a role at once. Image by image both give
    the same label and the same decision, so the record of the triage step describes the
    ``auto_accepted`` column and not merely a column with the same count."""
    monkeypatch.chdir(REPO_ROOT)
    spec = ModelSpec(**yaml.safe_load(Path("configs/embed.yaml").read_text())["selected"])
    version = yaml.safe_load(Path("configs/labeling.yaml").read_text())["frozen_prompts"]
    config = settings.load(Path("configs/catalog.yaml"))
    classes = {t: list(scoreable_classes(t)) for t in LABEL_TYPES}
    given = frozen.load(
        json.loads(Path("reports/calibration.json").read_text()),
        [
            json.loads(Path(f"reports/{name}.json").read_text())
            for name in ("triage", "triage_pool")
        ],
        classes,
        model_id=spec.model_id,
        prompts=version,
    )
    prompt_set = load_prompt_set(Path("configs/prompts") / f"{version}.yaml")
    text_path = textstore.text_store_path(
        Path("artifacts/text_embeddings"), spec.text_slug, version
    )
    for role in splits.OPEN_ROLES:
        scored = inputs.load_role(role, spec, Path("artifacts/embeddings"), prompt_set, text_path)
        truth = truth_of(role)
        written: dict[str, dict[str, tuple[str, bool]]] = defaultdict(dict)
        for row in rows(f"artifacts/semantics/bdd100k-{role}.parquet"):
            written[row["label_type"]][row["image_id"]] = (row["label"], row["auto_accepted"])
        for label_type in LABEL_TYPES:
            own = scored[label_type]
            predicted = predict(own.scores)
            probabilities = np.exp(
                temperature.log_probabilities(own.scores, given.scales[label_type])
            )
            confidence = probabilities[np.arange(len(predicted)), predicted]
            rule = config.for_label(label_type)
            policies = given.thresholds[rule.chosen_on].policies
            accepted = policies[label_type][(rule.target, rule.rule)].accepts(confidence, predicted)
            defined = [image for image, row in truth.items() if row[label_type] != UNDEFINED]
            assert len(defined) == len(predicted)
            separately = {
                image: (classes[label_type][k], bool(a))
                for image, k, a in zip(defined, predicted, accepted, strict=True)
            }
            together = {image: written[label_type][image] for image in defined}
            differing = [image for image in defined if separately[image] != together[image]]
            assert differing == [], (role, label_type, len(differing))
