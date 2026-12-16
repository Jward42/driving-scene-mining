import json
import math
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from dsm import runinfo
from dsm.calib.evaluate import FITTED, NATIVE
from dsm.data import splits
from dsm.eval import metrics
from dsm.final import evaluate, frozen, rehearsal
from dsm.label import evaluate as zero_shot
from dsm.label.prompts import LABEL_TYPES, scoreable_classes
from dsm.retrieval import queries
from dsm.retrieval import store as query_store
from dsm.schemas import BDD_BOX_CATEGORIES, box_count_column
from dsm.triage.evaluate import RULES
from tests.test_selection import ALL_PROMPTS, DIM, PROMPTS
from tests.test_triage import TriageRun
from tests.test_tuning import load_script

CLASSES = {"kind": ["a", "b", "c"]}


def records(
    *,
    scale: float = 50.0,
    thresholds: dict[str, dict[str, float | None]] | None = None,
    fit_role: str = "dev",
    check_role: str = "probe_train",
) -> tuple[dict[str, object], dict[str, object]]:
    """A calibration and a triage record for one label type with the classes a, b and c."""
    given = thresholds or {}
    calibration = {
        "encoder": "model",
        "prompts": "v9",
        "settings": {
            "native_scale": 100.0,
            "low": 1.0,
            "high": 1000.0,
            "bins": 10,
            "folds": 2,
            "seed": 0,
            "resamples": 20,
            "level": 0.9,
        },
        "kind": {"scale": scale},
    }
    triage = {
        "encoder": "model",
        "prompts": "v9",
        "fit_role": fit_role,
        "check_role": check_role,
        "native_scale": 100.0,
        "scales": {"kind": scale},
        "settings": {"targets": [0.8], "guard_level": 0.95, "interval_level": 0.95},
        "kind": {
            "rules": [
                {
                    "target": 0.8,
                    "rule": name,
                    "thresholds": given.get(name, {"a": 0.6, "b": 0.6, "c": 0.6}),
                }
                for name in RULES
            ]
        },
    }
    return calibration, triage


def load(calibration: dict[str, object], *triage: dict[str, object]) -> frozen.Frozen:
    return frozen.load(calibration, triage, CLASSES, model_id="model", prompts="v9")


def test_frozen_choices_are_read_back_as_they_were_recorded() -> None:
    # The record lists classes in alphabetical order; the class list has its own.
    per_class = {"per_class": {"c": None, "a": 0.9, "b": 0.7}}
    calibration, triage = records(thresholds=per_class)
    pool = records(fit_role="probe_train", check_role="dev")[1]
    given = frozen.load(
        calibration, [triage, pool], {"kind": ["b", "a", "c"]}, model_id="model", prompts="v9"
    )
    assert (given.native_scale, given.scales) == (100.0, {"kind": 50.0})
    assert (given.calibration.bins, given.calibration.resamples) == (10, 20)
    assert given.triage.targets == (0.8,)
    # One set of thresholds per record, by the role it was chosen on, in the order given.
    assert list(given.thresholds) == ["dev", "probe_train"]
    chosen_on_dev, chosen_on_pool = given.thresholds.values()
    assert (chosen_on_dev.fit_role, chosen_on_dev.check_role) == ("dev", "probe_train")
    assert (chosen_on_pool.fit_role, chosen_on_pool.check_role) == ("probe_train", "dev")
    assert chosen_on_pool.policies["kind"][(0.8, "per_class")].thresholds == (0.6,) * 3
    policies = chosen_on_dev.policies
    assert list(policies["kind"]) == [(0.8, name) for name in RULES]
    rule = policies["kind"][(0.8, "per_class")]
    # In the order of the class list; ``null`` accepts no label of the class.
    assert rule.thresholds == (0.7, 0.9, math.inf)
    assert (rule.per_class, rule.guarded) == (True, False)
    guarded = policies["kind"][(0.8, "single_guarded")]
    assert (guarded.per_class, guarded.guarded, guarded.thresholds) == (False, True, (0.6,) * 3)


def test_records_that_do_not_belong_together_are_refused() -> None:
    calibration, triage = records()
    for key in ("encoder", "prompts"):
        with pytest.raises(ValueError, match="the calibration record was made for"):
            load(calibration | {key: "x"}, triage)
        with pytest.raises(ValueError, match="the triage record was made for"):
            load(calibration, triage | {key: "x"})
    # Thresholds are values of the confidence under one scale.
    with pytest.raises(ValueError, match="chosen under other scales"):
        load(calibration, records(scale=51.0)[1])
    with pytest.raises(ValueError, match="chosen under other scales"):
        load(calibration, triage | {"native_scale": 90.0})
    # A set goes by the role it was chosen on, and the sets are shown in one table.
    pool = records(fit_role="probe_train", check_role="dev")[1]
    assert list(load(calibration, pool, triage).thresholds) == ["probe_train", "dev"]
    with pytest.raises(ValueError, match="two triage records hold thresholds chosen on dev"):
        load(calibration, triage, triage)
    with pytest.raises(ValueError, match="made with different targets or levels"):
        load(calibration, triage, pool | {"settings": triage["settings"] | {"guard_level": 0.9}})  # type: ignore[operator]
    with pytest.raises(ValueError, match="no triage record"):
        load(calibration)
    # The second record is checked like the first.
    with pytest.raises(ValueError, match="the triage record was made for"):
        load(calibration, triage, pool | {"prompts": "x"})
    with pytest.raises(ValueError, match="chosen under other scales"):
        load(calibration, triage, records(scale=51.0, fit_role="probe_train", check_role="dev")[1])

    def with_rules(change: object) -> dict[str, object]:
        rules = json.loads(json.dumps(triage["kind"]))["rules"]
        change(rules)  # type: ignore[operator]
        return triage | {"kind": {"rules": rules}}

    with pytest.raises(ValueError, match="every rule at every target once"):
        load(calibration, with_rules(lambda rules: rules.pop()))
    with pytest.raises(ValueError, match="recorded twice"):
        load(calibration, with_rules(lambda rules: rules.append(rules[0])))
    with pytest.raises(ValueError, match="unknown rule"):
        load(calibration, with_rules(lambda rules: rules[0].update(rule="other")))
    with pytest.raises(ValueError, match="thresholds for other classes"):
        load(calibration, with_rules(lambda rules: rules[0]["thresholds"].pop("a")))
    with pytest.raises(ValueError, match="thresholds for other classes"):
        load(calibration, with_rules(lambda rules: rules[0]["thresholds"].update(d=0.5)))
    # A rule with one threshold cannot hold two.
    with pytest.raises(ValueError, match="one threshold, but the record holds several"):
        load(calibration, with_rules(lambda rules: rules[0]["thresholds"].update(a=0.7)))
    with pytest.raises(ValueError, match="every rule at every target once"):
        load(calibration, with_rules(lambda rules: rules[0].update(target=0.9)))


def test_digests_follow_content_and_names(tmp_path: Path) -> None:
    (tmp_path / "pkg" / "deep").mkdir(parents=True)
    (tmp_path / "pkg" / "a.py").write_text("x = 1\n")
    (tmp_path / "pkg" / "deep" / "b.py").write_text("y = 2\n")
    (tmp_path / "pkg" / "notes.txt").write_text("not code\n")
    (tmp_path / "script.py").write_text("z = 3\n")
    roots = [tmp_path / "pkg", tmp_path / "script.py"]
    first = frozen.code_digest(roots, tmp_path)
    assert first == frozen.code_digest(reversed(roots), tmp_path)
    (tmp_path / "pkg" / "notes.txt").write_text("still not code\n")
    assert frozen.code_digest(roots, tmp_path) == first
    (tmp_path / "pkg" / "deep" / "b.py").write_text("y = 3\n")
    changed = frozen.code_digest(roots, tmp_path)
    assert changed != first
    (tmp_path / "pkg" / "deep" / "b.py").rename(tmp_path / "pkg" / "deep" / "c.py")
    assert frozen.code_digest(roots, tmp_path) not in (first, changed)
    # SHA-256 of "z = 3\n", worked out with sha256sum.
    assert frozen.file_digests([tmp_path / "script.py"]) == {
        (tmp_path / "script.py").as_posix(): (
            "1636baf59137ea08b410b795143377a892f1d6d41725aee1d7862094443e0b7c"
        )
    }


def test_label_type_applies_the_frozen_rules_and_measures_defined_images_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Five images; scale 50 on these gaps gives confidences that are easy to work out.
    scores = np.array(
        [
            [0.30, 0.20, 0.20],  # a, right
            [0.30, 0.20, 0.20],  # a, wrong: the truth is b
            [0.20, 0.25, 0.20],  # b, right
            [0.20, 0.20, 0.30],  # c, truth undefined
            [0.20, 0.21, 0.20],  # b, right, barely
        ],
        dtype=np.float32,
    )
    truth = ["a", "b", "b", "undefined", "b"]
    per_class = {"per_class": {"a": 0.9, "b": 0.5, "c": None}}
    given = load(*records(thresholds=per_class))
    # Each class has its own axis, so an image's embedding is its row of scores. The
    # training pool is mostly "a"; the evaluated images are mostly "b".
    result = evaluate.label_type(
        "kind", CLASSES["kind"], scores, np.eye(3, dtype=np.float32), truth, ["a", "a", "b"], given
    )

    # softmax of 50 times the scores: e^5 / (e^5 + 2) for a gap of 0.1 to both others.
    strong = math.exp(5) / (math.exp(5) + 2)
    medium = math.exp(2.5) / (math.exp(2.5) + 2)
    weak = math.exp(0.5) / (math.exp(0.5) + 2)
    assert result.confidence == pytest.approx([strong, strong, medium, strong, weak], rel=1e-5)
    # The undefined image has a label and a confidence and takes part in nothing else.
    assert result.zero_shot.predicted_index.tolist() == [0, 0, 1, 2, 1]
    assert (result.zero_shot.n_images, result.zero_shot.n_undefined) == (5, 1)
    assert result.zero_shot.accuracy == 0.75
    # The baseline predicts the majority of the training pool, not of the images it is
    # scored on: one of the four is "a".
    assert (result.zero_shot.majority_class, result.zero_shot.majority_accuracy) == ("a", 0.25)
    assert (result.scored_differently, result.score_entries_differing) == (0, 0)
    assert result.predicted.tolist() == [0, 0, 1, 2, 1]
    assert result.calibration.n == 4
    assert list(result.calibration.variants) == [NATIVE, FITTED]
    assert result.calibration.variants[FITTED].scales == (50.0,)
    assert result.calibration.variants[NATIVE].scales == (100.0,)
    assert result.calibration.variants[FITTED].summary.mean_confidence == pytest.approx(
        (2 * strong + medium + weak) / 4, rel=1e-5
    )
    everything = result.accept_all
    assert (everything.n, everything.accepted, everything.correct) == (4, 4, 3)
    # One threshold of 0.6: both a labels (0.987) and the first b label (0.859) pass, the
    # second b label (0.452) does not.
    assert list(result.rules) == ["dev"]
    single = result.rules["dev"][(0.8, "single")].outcome
    assert (single.n, single.accepted, single.correct) == (4, 3, 2)
    # Per class: a needs 0.9 and passes twice, b needs 0.5 and passes once.
    applied = result.rules["dev"][(0.8, "per_class")]
    assert (applied.outcome.accepted, applied.outcome.correct) == (3, 2)
    assert [(o.n, o.accepted, o.correct) for o in applied.by_class] == [
        (2, 2, 1),
        (2, 1, 1),
        (0, 0, 0),
    ]

    table = evaluate.predictions(["i0", "i1", "i2", "i3", "i4"], {"kind": truth}, {"kind": result})
    assert table.column_names == ["image_id", "label_type", "truth", "predicted", "confidence"]
    assert table.to_pylist()[3] == {
        "image_id": "i3",
        "label_type": "kind",
        "truth": "undefined",
        "predicted": "c",
        "confidence": pytest.approx(strong, rel=1e-5),
    }
    with pytest.raises(ValueError, match="one truth and one label per image"):
        evaluate.predictions(["i0"], {"kind": truth}, {"kind": result})

    # The two scorings need not agree to the last bit. Here the scoring of the four images
    # with a defined truth on their own makes the last of them a "c", by a wide margin.
    scoring = evaluate.similarities

    def other_bits(embeddings: np.ndarray, class_matrix: np.ndarray) -> np.ndarray:
        scored = scoring(embeddings, class_matrix).copy()
        if len(embeddings) == 4:
            scored[3] = [0.20, 0.20, 0.30]
        return scored

    monkeypatch.setattr(evaluate, "similarities", other_bits)
    flipped = evaluate.label_type(
        "kind", CLASSES["kind"], scores, np.eye(3, dtype=np.float32), truth, ["a", "a", "b"], given
    )
    assert (flipped.scored_differently, flipped.score_entries_differing) == (1, 2)
    # The zero-shot table counts the scoring of all images, as the step it repeats did ...
    assert flipped.zero_shot.predicted_index.tolist() == [0, 0, 1, 2, 1]
    assert flipped.zero_shot.accuracy == 0.75
    # ... and the rules the other one: the last label is now a confident wrong "c".
    assert flipped.accept_all.correct == 2
    assert flipped.rules["dev"][(0.8, "single")].outcome.accepted == 4
    # Label and confidence are exported as the pair the rules saw.
    assert flipped.predicted.tolist() == [0, 0, 1, 2, 2]
    last = evaluate.predictions(
        ["i0", "i1", "i2", "i3", "i4"], {"kind": truth}, {"kind": flipped}
    ).to_pylist()[4]
    assert (last["truth"], last["predicted"]) == ("b", "c")
    assert last["confidence"] == pytest.approx(strong, rel=1e-5)


def test_comparison_is_exact_and_names_what_differs() -> None:
    record = {
        "labels": {"kind": {"n": 4, "share": 0.123456789, "flag": True, "parts": [1.5, (2, 3)]}},
        "extra": "not looked at",
    }
    same = [
        rehearsal.Reference(("labels", "kind", "n"), 4),
        rehearsal.Reference(("labels", "kind", "share"), 0.123457, digits=6),
        rehearsal.Reference(("labels", "kind", "parts"), [1.5, [2, 3]]),
        rehearsal.Reference(
            ("labels", "kind"), record["labels"]["kind"] | {"parts": [1.5, [2, 3]]}
        ),
    ]
    outcome = rehearsal.compare(record, same)
    # Single values: 1 + 1 + 3 + (1 + 1 + 1 + 3).
    assert (outcome.compared, outcome.differences) == (11, ())

    def differing(path: tuple[str | int, ...], value: object, digits: int | None = None) -> str:
        found = rehearsal.compare(record, [rehearsal.Reference(path, value, digits)])
        assert len(found.differences) == 1
        return found.differences[0]

    kind = ("labels", "kind")
    # No tolerance: the ninth decimal counts unless the earlier record was rounded.
    assert "0.123456789, earlier 0.123456788" in differing((*kind, "share"), 0.123456788)
    assert "earlier 0.123457" in differing((*kind, "share"), 0.123457)
    assert "earlier 0.123456" in differing((*kind, "share"), 0.123456, digits=6)
    # A count that became a float, or a flag that became a count, has changed.
    assert "labels.kind.n: 4, earlier 4.0" in differing((*kind, "n"), 4.0)
    assert "earlier 1" in differing((*kind, "flag"), 1)
    assert "labels.kind.parts[1][0]: 2, earlier 5" in differing((*kind, "parts"), [1.5, [5, 3]])
    assert "another number of entries" in differing((*kind, "parts"), [1.5])
    assert "other keys" in differing(kind, {"n": 4})
    assert "labels.other.n: missing" in differing(("labels", "other", "n"), 4)
    assert "labels.kind.parts.5: missing" in differing((*kind, "parts", 5), 4)

    # Settings that are handed on sit among the results. They are compared like the rest,
    # so that a record of another shape is still found, and are not counted as agreement.
    scored = {"queries": {"q": {"at": [{"k": 1, "hits": 0.5}, {"k": 3, "hits": 2}], "size": 9}}}
    whole = rehearsal.Reference(("queries",), scored["queries"])
    results_only = rehearsal.Reference(
        ("queries",), scored["queries"], handed_on=frozenset({"k", "size"})
    )
    assert rehearsal.compare(scored, [whole]).compared == 5
    assert rehearsal.compare(scored, [results_only]) == rehearsal.Rehearsal(2, ())
    other_k = {"queries": {"q": {"at": [{"k": 1, "hits": 0.5}, {"k": 5, "hits": 2}], "size": 9}}}
    found = rehearsal.compare(other_k, [results_only])
    assert found.compared == 2 and found.differences == ("queries.q.at[1].k: 5, earlier 3",)


def test_references_take_each_role_from_its_place_in_the_earlier_records() -> None:
    def outcome(n: int) -> dict[str, int]:
        return {"n": n}

    calibration = {
        "kind": {
            "fit": {
                "n": 10,
                "native": {"ece": 0.1, "scales": [100.0]},
                "in_sample": {"ece": 0.2, "scales": [50.0]},
                "cross_fitted": {},
            },
            "held_out": {"n": 30, "native": {"ece": 0.3}, "fitted": {"ece": 0.4, "scales": [50.0]}},
        }
    }
    triage = {
        "fit_role": "dev",
        "check_role": "probe_train",
        "kind": {
            "accept_all_fit": outcome(10),
            "accept_all_check": outcome(30),
            "rules": [{"target": 0.8, "rule": "single", "fit": outcome(1), "check": outcome(3)}],
        },
    }
    # A second set, chosen on the other role: what was "fit" there is the training pool.
    pool = {
        "fit_role": "probe_train",
        "check_role": "dev",
        "kind": {
            "accept_all_fit": outcome(30),
            "accept_all_check": outcome(10),
            "rules": [{"target": 0.8, "rule": "single", "fit": outcome(7), "check": outcome(5)}],
        },
    }
    retrieval = {
        "settings": {"ks": [1]},
        "queries_sha256": "d",
        "roles": {"dev": {"together": [1]}, "probe_train": {"together": [3]}},
    }
    earlier = {"calibration": calibration, "triage": [triage, pool], "retrieval": retrieval}
    fit = {
        r.path: (r.value, r.digits)
        for r in rehearsal.references(
            "fit",
            "dev",
            ["kind"],
            **earlier,
            tuning={"kind": {"accuracy": 0.5, "macro_f1": 0.4, "balanced_accuracy": 0.3}},
            probes={"kind": {"all": {}}},
        )
    }
    check = {
        r.path: (r.value, r.digits)
        for r in rehearsal.references("check", "probe_train", ["kind"], **earlier)
    }
    base = ("labels", "kind")
    # The scale applied to the role it was fitted on is "in_sample" there, and "fitted" on
    # the role it was checked on.
    assert fit[(*base, "calibration", "fitted", "ece")] == (0.2, None)
    assert check[(*base, "calibration", "fitted", "ece")] == (0.4, None)
    assert fit[(*base, "calibration", "native", "ece")][0] == 0.1
    assert (fit[(*base, "calibration", "n")][0], check[(*base, "calibration", "n")][0]) == (10, 30)
    assert fit[(*base, "triage", "accept_all")][0] == {"n": 10}
    assert check[(*base, "triage", "accept_all")][0] == {"n": 30}
    chosen_on = (*base, "triage", "chosen_on")
    assert fit[(*chosen_on, "dev", 0, "outcome")][0] == {"n": 1}
    assert check[(*chosen_on, "dev", 0, "outcome")][0] == {"n": 3}
    assert fit[(*chosen_on, "probe_train", 0, "outcome")][0] == {"n": 5}
    assert check[(*chosen_on, "probe_train", 0, "outcome")][0] == {"n": 7}
    # Accepting everything does not depend on a threshold and is listed once.
    assert sum(path[-1] == "accept_all" for path in fit) == 1
    # A record about two other roles says nothing about this one.
    with pytest.raises(ValueError, match="a triage record says nothing about test"):
        rehearsal.references("check", "test", ["kind"], **earlier)
    # What the final evaluation reads from these records and hands on is not compared
    # with itself: the scale, the rule's name and target, the retrieval settings.
    assert not any("scales" in path or path[-1] in ("rule", "target") for path in fit | check)
    assert not any(path[:2] == ("retrieval", "settings") for path in fit | check)
    assert all(
        r.handed_on
        == (frozenset({"k", "size", "draws"}) if r.path[0] == "retrieval" else frozenset())
        for r in rehearsal.references("check", "probe_train", ["kind"], **earlier)
    )
    assert fit[("retrieval", "roles", "dev")][0] == {"together": [1]}
    assert check[("retrieval", "roles", "probe_train")][0] == {"together": [3]}
    # Scores of the prompt set were recorded with six decimals, for the tuned role only.
    assert fit[(*base, "zero_shot", "macro_f1")] == (0.4, 6)
    assert fit[("probes",)][0] == {"kind": {"all": {}}}
    assert set(fit) - set(check) == {
        ("probes",),
        ("retrieval", "roles", "dev"),
        *((*base, "zero_shot", name) for name in ("accuracy", "macro_f1", "balanced_accuracy")),
    }


QUERY_SET = queries.QuerySet.model_validate(
    {
        "version": "q0",
        "queries": [
            {
                "id": "night_person",
                "description": "A pedestrian at night.",
                "texts": ["a person at night", "people on a street at night"],
                "attributes": {"timeofday": ["night"]},
                "boxes": [{"any_of": ["person"]}],
            },
            {
                "id": "snow",
                "description": "Snow.",
                "texts": ["a snowy road", "snow on the street"],
                "attributes": {"weather": ["snowy"]},
            },
        ],
    }
)


def encode_queries(texts: list[str]) -> np.ndarray:
    """A stand-in text encoder: a sentence points along the axis of the class it names."""
    rows = np.zeros((len(texts), DIM), dtype=np.float32)
    for row, text in zip(rows, texts, strict=True):
        label_type, name = ("timeofday", "night") if "night" in text else ("weather", "snowy")
        row[ALL_PROMPTS.index(PROMPTS.prompts(label_type)[name][0])] = 1.0
    return rows


class FinalRun(TriageRun):
    """Every earlier step run on small synthetic roles, and the final script's command line.

    The test role is larger than dev, as the real one is, and every third of its images
    carries the label of another class than the one it shows (every fourth in the open
    roles), so thresholds that held on dev do not hold on it.
    """

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        test_images: int = 192,
    ) -> None:
        super().__init__(tmp_path, monkeypatch)
        names = [scoreable_classes(t) for t in LABEL_TYPES]
        self.shown["test"] = {
            f"test-{i:03d}": tuple(c[i % len(c)] for c in names) for i in range(test_images)
        }
        self.rows["test"] = {
            image: tuple(c[(i + (i % 3 == 0)) % len(c)] for c in names)
            for i, image in enumerate(self.shown["test"])
        }
        self.write_store("test", self.spec)
        # Ids are open: the script checks a store against them before it reads a label.
        monkeypatch.setattr(splits, "load_ids", lambda role, **_: sorted(self.shown[role]))
        self.log = tmp_path / "access_log.jsonl"
        self.log.write_text(
            json.dumps(
                {"utc": "2026-01-01T00:00:00+00:00", "kind": "objects", "purpose": "A count."}
            )
            + "\n"
        )
        monkeypatch.setattr(splits, "DEFAULT_ACCESS_LOG", self.log)
        # The store of labels as far as the script looks at it before it asks for a label
        # of a locked role: a manifest that names the role's file, and a file of that name.
        self.labels_dir = tmp_path / "label-store"
        self.label_file = splits.labels_path("image_labels", "test", self.labels_dir)
        self.label_file.parent.mkdir(parents=True)
        self.label_file.write_bytes(b"never parsed")
        self.store_manifest = self.labels_dir / splits.STORE_MANIFEST_NAME
        self.store_manifest.write_text(
            json.dumps({"files": {"image_labels/test.parquet": "a digest"}})
        )
        monkeypatch.setattr(splits, "DEFAULT_ARTIFACT_DIR", self.labels_dir)
        (tmp_path / "lock").write_text("pinned\n")
        (tmp_path / "protocol.yaml").write_text("fits: {}\n")
        (tmp_path / "queries").mkdir()
        (tmp_path / "queries" / "q0.yaml").write_text(yaml.safe_dump(QUERY_SET.model_dump()))
        query_store.write_query_store(
            query_store.query_store_path(tmp_path / "text", self.spec.text_slug, "q0"),
            QUERY_SET,
            self.spec.text_model_id,
            encode_queries,
        )
        (tmp_path / "retrieval.yaml").write_text(
            yaml.safe_dump(
                {
                    "queries": "q0",
                    "queries_sha256": queries.digest(QUERY_SET),
                    "subsets": {"draws": 10},
                    "ks": [1, 3, 50],
                    "min_relevant": 3,
                    "seed": 0,
                    "bootstrap": {"resamples": 20, "level": 0.9},
                }
            )
        )
        (tmp_path / "probe.yaml").write_text(
            yaml.safe_dump(
                {
                    "budgets": [8],
                    "seeds": 2,
                    "folds": 2,
                    "alphas": [1.0, 0.01],
                    "tolerance": 0.0001,
                    "threads": 2,
                }
            )
        )
        shared = [
            *("--encoder", str(tmp_path / "embed.yaml")),
            *("--embeddings-root", str(tmp_path / "embeddings")),
            *("--text-root", str(tmp_path / "text")),
        ]
        labeling = ["--labeling", str(tmp_path / "labeling.yaml")]
        earlier = tmp_path / "earlier"
        self.records = {
            name: earlier / f"{name}.json"
            for name in (
                "calibration",
                "triage",
                "triage_pool",
                "retrieval",
                "prompt_tuning",
                "linear_probe",
            )
        }
        # The second set of thresholds: the same settings with the two roles swapped.
        settings = yaml.safe_load((tmp_path / "triage.yaml").read_text())
        (tmp_path / "triage_pool.yaml").write_text(
            yaml.safe_dump(settings | {"fit_role": "probe_train", "check_role": "dev"})
        )
        # The earlier steps, by their own scripts, in the order the pipeline runs them.
        load_script("calibrate").main(
            [
                *shared,
                *labeling,
                *("--config", str(tmp_path / "calibration.yaml")),
                *("--report", str(earlier / "calibration.md")),
                *("--metrics", str(self.records["calibration"])),
                *("--figure", str(earlier / "calibration.png")),
            ]
        )
        for name in ("triage", "triage_pool"):
            load_script("triage").main(
                [
                    *shared,
                    *labeling,
                    *("--config", str(tmp_path / f"{name}.yaml")),
                    *("--calibration", str(self.records["calibration"])),
                    *("--report", str(earlier / f"{name}.md")),
                    *("--metrics", str(self.records[name])),
                    *("--figure", str(earlier / f"{name}.png")),
                ]
            )
        load_script("retrieval").main(
            [
                *shared,
                *("--config", str(tmp_path / "retrieval.yaml")),
                *("--queries-dir", str(tmp_path / "queries")),
                *("--report", str(earlier / "retrieval.md")),
                *("--metrics", str(self.records["retrieval"])),
                *("--figure", str(earlier / "retrieval.png")),
            ]
        )
        load_script("linear_probe").main(
            [
                *shared,
                *labeling,
                *("--config", str(tmp_path / "probe.yaml")),
                *("--cache-root", str(tmp_path / "cache")),
                *("--report", str(earlier / "linear_probe.md")),
                *("--metrics", str(self.records["linear_probe"])),
                *("--units", str(earlier / "linear_probe_units.json")),
            ]
        )
        # The scores of the prompt set as the tuning records them, worked out from what the
        # images show and what their labels say and not from any embedding.
        tuned = {}
        for position, label_type in enumerate(LABEL_TYPES):
            classes = list(names[position])
            matrix = metrics.confusion_matrix(
                metrics.encode([row[position] for row in self.rows["dev"].values()], classes),
                metrics.encode([row[position] for row in self.shown["dev"].values()], classes),
                len(classes),
            )
            tuned[label_type] = {
                "accuracy": round(metrics.accuracy(matrix), 6),
                "macro_f1": round(metrics.macro_f1(matrix), 6),
                "balanced_accuracy": round(metrics.balanced_accuracy(matrix), 6),
            }
        self.records["prompt_tuning"].write_text(json.dumps({"v0": tuned}))
        # The tables of the prompt set as its tuning report prints them, from scores that say
        # outright what each image shows.
        printed = []
        for position, label_type in enumerate(LABEL_TYPES):
            classes = list(names[position])
            shown = metrics.encode([row[position] for row in self.shown["dev"].values()], classes)
            printed.append(
                zero_shot.render_result(
                    zero_shot.evaluate(
                        label_type,
                        classes,
                        np.eye(len(classes), dtype=np.float32)[shown],
                        [row[position] for row in self.rows["dev"].values()],
                        [row[position] for row in self.rows["probe_train"].values()],
                    )
                )
            )
        (earlier / "prompts").mkdir()
        (earlier / "prompts" / "v0.md").write_text("# Prompt set `v0`\n\n" + "\n".join(printed))
        self.out = tmp_path / "final"
        self.command = [
            *shared,
            *labeling,
            *("--probe-config", str(tmp_path / "probe.yaml")),
            *("--queries-dir", str(tmp_path / "queries")),
            *("--calibration", str(self.records["calibration"])),
            *("--triage", str(self.records["triage"]), str(self.records["triage_pool"])),
            *("--retrieval", str(self.records["retrieval"])),
            *("--tuning", str(self.records["prompt_tuning"])),
            *("--tuning-reports", str(earlier / "prompts")),
            *("--probes", str(self.records["linear_probe"])),
            *("--probe-units", str(earlier / "linear_probe_units.json")),
            *("--lock-file", str(tmp_path / "lock")),
            *("--review-protocol", str(tmp_path / "protocol.yaml")),
            *("--cache-root", str(tmp_path / "cache")),
            *("--out-dir", str(self.out)),
        ]
        self.script = load_script("final_eval")
        # A locked role is evaluated into one directory only; here it is this run's.
        monkeypatch.setattr(self.script, "LOCKED_OUT_DIR", self.out.resolve())
        #: Where the evaluation of the test role is told to put its table of labels.
        self.predictions = tmp_path / "private" / "predictions.parquet"
        self.locked = (*UNLOCK, "--predictions", str(self.predictions))
        self.capsys = capsys
        self.reads.clear()
        capsys.readouterr()

    def load_labels(self, kind: str, role: str, **kwargs: object) -> pa.Table:
        table = super().load_labels(kind, role, **kwargs)
        for category in BDD_BOX_CATEGORIES:
            table = table.append_column(box_count_column(category), pa.array([0] * len(table)))
        people = pa.array([int(i % 2 == 0) for i in range(len(table))])
        return table.set_column(
            table.column_names.index(box_count_column("person")), box_count_column("person"), people
        )

    def main(self, role: str, *extra: str) -> str:
        self.script.main(["--role", role, *self.command, *extra])
        return self.capsys.readouterr().out

    def record(self, role: str) -> dict[str, object]:
        return json.loads((self.out / f"final_{role}.json").read_text())

    def files(self) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in sorted(self.out.rglob("*")) if p.is_file()}

    def cache(self) -> dict[Path, bytes]:
        """Every file under the probe cache: the earlier step's and any other."""
        root = self.root / "cache"
        return {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}

    def change(self, name: str, edit: object) -> None:
        """Rewrite one of the earlier records after ``edit`` changed it in place."""
        record = json.loads(self.records[name].read_text())
        edit(record)  # type: ignore[operator]
        self.records[name].write_text(json.dumps(record))


def test_rehearsal_gives_the_earlier_numbers_again_on_both_open_roles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = FinalRun(tmp_path, monkeypatch, capsys)
    finished = run.cache()
    predictions = tmp_path / "predictions" / "dev.parquet"
    out = run.main("dev", "--predictions", str(predictions))
    # The probes of the earlier step are found again, and its cache is left as it was.
    assert "0 probes fitted" in out
    assert run.cache() == finished
    assert run.reads == [("image_labels", "probe_train", {}), ("image_labels", "dev", {})]
    assert pq.read_table(predictions).num_rows == 3 * 144
    dev = run.record("dev")
    passed = dev["rehearsal"]
    assert dev["role"] == "dev" and passed["values_compared"] > 100  # type: ignore[index]
    # Every probe with its strength and confusion matrix, and the printed zero-shot tables.
    assert passed["probe_values_compared"] > 100 and passed["tables_compared"] == 3  # type: ignore[index]
    assert dev["probes"] == json.loads(run.records["linear_probe"].read_text())
    weather = dev["labels"]["weather"]  # type: ignore[index]
    # Every fourth label is wrong.
    assert weather["zero_shot"]["accuracy"] == 0.75
    assert weather["zero_shot"]["n_images"] == weather["calibration"]["n"] == 144
    assert weather["triage"]["accept_all"]["correct"] == 108
    assert (weather["scored_differently"], weather["score_entries_differing"]) == (0, 0)
    # The thresholds applied are in the record, as the triage recorded them.
    assert list(weather["triage"]["chosen_on"]) == ["dev", "probe_train"]
    for chosen_on, name in (("dev", "triage"), ("probe_train", "triage_pool")):
        earlier_rules = json.loads(run.records[name].read_text())["weather"]["rules"]
        assert [r["thresholds"] for r in weather["triage"]["chosen_on"][chosen_on]] == [
            r["thresholds"] for r in earlier_rules
        ]
    assert "frozen" in dev and "run" not in dev and "access_log_before" not in dev
    assert sorted(dev["frozen"]["files"]) == sorted(  # type: ignore[index]
        Path(p).as_posix()
        for p in (
            tmp_path / "embed.yaml",
            tmp_path / "labeling.yaml",
            tmp_path / "probe.yaml",
            Path("configs/prompts/v0.yaml"),
            tmp_path / "queries" / "q0.yaml",
            run.records["calibration"],
            run.records["triage"],
            run.records["triage_pool"],
            run.records["retrieval"],
            tmp_path / "lock",
            tmp_path / "protocol.yaml",
        )
    )
    text = (run.out / "final_dev.md").read_text()
    assert "these are not held-out numbers" in text
    assert f"{passed['values_compared']:,} recorded values" in text  # type: ignore[index]
    assert "the printed zero-shot tables of 3 label types" in text
    assert "one of the sets of thresholds was chosen on it" in text
    assert "The rows whose thresholds were chosen on `dev` show how the rules were fitted" in text
    assert "| weather | `dev` | 70% | one threshold, plain |" in text
    assert "| weather | `probe_train` | 70% | one threshold, plain |" in text
    assert "## Linear probes" in text and "8 per class" in text
    # The access log is read for the test role only.
    assert "A count." not in text

    run.reads.clear()
    out = run.main("probe_train")
    assert "probes fitted" not in out
    assert run.reads == [("image_labels", "probe_train", {})]
    pool = run.record("probe_train")
    # Probes are fitted on this role and are not scored on it.
    assert pool["probes"] is None
    assert list(pool["rehearsal"]) == ["values_compared"]  # type: ignore[call-overload]
    assert pool["frozen"] == dev["frozen"]
    # The larger pool is also scored in parts of the size of the dev pool, as before.
    earlier = json.loads(run.records["retrieval"].read_text())["roles"]["probe_train"]
    assert pool["retrieval"]["roles"] == {"probe_train": earlier}  # type: ignore[index]
    assert earlier["queries"]["snow"]["subsets"]["size"] == 144
    text = (run.out / "final_probe_train.md").read_text()
    assert "## Linear probes" not in text and "which is why they are left out here" in text
    assert "of a random part: mean (range)" in text
    assert "The rows whose thresholds were chosen on `probe_train` show how the rules" in text
    assert run.cache() == finished

    first = run.files()
    assert sorted(first) == [
        "final_dev.json",
        "final_dev.md",
        "final_probe_train.json",
        "final_probe_train.md",
    ]
    run.main("dev")
    run.main("probe_train")
    assert run.files() == first
    # The number of threads belongs to the frozen probe settings and cannot be passed in.
    with pytest.raises(SystemExit):
        run.main("dev", "--threads", "1")
    capsys.readouterr()


def test_a_number_that_differs_stops_the_rehearsal_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = FinalRun(tmp_path, monkeypatch, capsys)

    def nudge_ece(record: dict) -> None:  # type: ignore[type-arg]
        record["weather"]["fit"]["native"]["ece"] += 1e-12

    run.change("calibration", nudge_ece)
    with pytest.raises(SystemExit, match="1 differences from the earlier records") as stopped:
        run.main("dev", "--predictions", str(tmp_path / "predictions.parquet"))
    assert "labels.weather.calibration.native.ece" in str(stopped.value)
    assert run.files() == {} and not (tmp_path / "predictions.parquet").exists()
    # The other role does not read that value and still passes.
    run.main("probe_train")
    assert sorted(run.files()) == ["final_probe_train.json", "final_probe_train.md"]

    # A threshold that is not the one the outcomes were recorded for: the rules accept other
    # labels than the record says.
    def raise_threshold(record: dict) -> None:  # type: ignore[type-arg]
        rule = next(
            r for r in record["weather"]["rules"] if (r["target"], r["rule"]) == (0.7, "single")
        )
        assert rule["fit"]["accepted"] == 144
        rule["thresholds"] = dict.fromkeys(rule["thresholds"], 0.999999)

    run.change("triage", raise_threshold)
    with pytest.raises(SystemExit, match="differences from the earlier records") as stopped:
        run.main("probe_train")
    assert "labels.weather.triage.chosen_on.dev.0.outcome.accepted: 0, earlier 216" in str(
        stopped.value
    )
    # The thresholds of the other set were left alone and still give what was recorded.
    assert "chosen_on.probe_train" not in str(stopped.value)

    # The second set is compared like the first, on the role it was chosen on as well.
    run = FinalRun(tmp_path / "pool", monkeypatch, capsys)

    def raise_pool_threshold(record: dict) -> None:  # type: ignore[type-arg]
        rule = next(
            r for r in record["weather"]["rules"] if (r["target"], r["rule"]) == (0.7, "single")
        )
        assert (rule["fit"]["accepted"], rule["check"]["accepted"]) == (216, 144)
        rule["thresholds"] = dict.fromkeys(rule["thresholds"], 0.999999)

    run.change("triage_pool", raise_pool_threshold)
    for role, earlier in (("dev", 144), ("probe_train", 216)):
        with pytest.raises(SystemExit, match="differences from the earlier records") as stopped:
            run.main(role)
        assert (
            f"labels.weather.triage.chosen_on.probe_train.0.outcome.accepted: 0, earlier {earlier}"
            in str(stopped.value)
        )
        assert "chosen_on.dev" not in str(stopped.value)

    # Scores of the prompt set are compared for the role they were tuned on.
    run = FinalRun(tmp_path / "again", monkeypatch, capsys)

    def other_score(record: dict) -> None:  # type: ignore[type-arg]
        record["v0"]["scene"]["macro_f1"] = 0.5

    run.change("prompt_tuning", other_score)
    with pytest.raises(SystemExit, match="labels.scene.zero_shot.macro_f1"):
        run.main("dev")
    run.main("probe_train")

    # So are its printed tables: one cell of a confusion matrix is enough.
    run = FinalRun(tmp_path / "tables", monkeypatch, capsys)
    printed = tmp_path / "tables" / "earlier" / "prompts" / "v0.md"
    text = printed.read_text()
    # The last row of the last confusion matrix: 12 gas stations labeled as tunnels.
    assert text.endswith("| gas stations | 0 | 0 | 0 | 0 | 12 | 24 |\n")
    printed.write_text(text[: -len("12 | 24 |\n")] + "13 | 23 |\n")
    with pytest.raises(
        SystemExit, match="labels.scene.zero_shot: tables differ from the tuning report"
    ):
        run.main("dev")

    # So are the probes, which the earlier step scored on that role: their summary ...
    run = FinalRun(tmp_path / "once more", monkeypatch, capsys)

    def other_probe(record: dict) -> None:  # type: ignore[type-arg]
        record["scene"]["all"]["macro_f1_mean"] += 0.000001

    run.change("linear_probe", other_probe)
    with pytest.raises(SystemExit, match="probes.scene.all.macro_f1_mean"):
        run.main("dev")
    run.main("probe_train")

    # ... and every single one, with the digest of the arrays it was scored on.
    run = FinalRun(tmp_path / "units", monkeypatch, capsys)
    units = tmp_path / "units" / "earlier" / "linear_probe_units.json"
    record = json.loads(units.read_text())
    record["identity"]["data"]["scene"] = "0" * 64
    record["records"][0]["alpha"] = 123.0
    units.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="2 differences") as stopped:
        run.main("dev")
    assert "units.identity.data.scene" in str(stopped.value)
    assert "units.records[0].alpha" in str(stopped.value)


def test_a_probe_that_is_not_found_again_is_a_difference_and_is_not_filed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = FinalRun(tmp_path, monkeypatch, capsys)
    finished = run.cache()
    assert len(finished) == 9
    # One finished probe is gone: the rehearsal would have to fit it.
    missing = next(iter(finished))
    missing.unlink()
    left = run.cache()
    with pytest.raises(SystemExit, match="1 of 9 probes were not found among the finished"):
        run.main("dev")
    # Nothing was written, and the directory of the earlier step holds what it held.
    assert run.files() == {} and run.cache() == left
    # Without the directory there is nothing to look the probes up in.
    run = FinalRun(tmp_path / "none", monkeypatch, capsys)
    (tmp_path / "none" / "cache" / run.spec.slug).rename(tmp_path / "none" / "elsewhere")
    with pytest.raises(SystemExit, match="is missing: run the probes first"):
        run.main("dev")
    assert run.reads == []


def test_records_and_stores_that_do_not_fit_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = FinalRun(tmp_path, monkeypatch, capsys)
    run.change("triage", lambda record: record.update(prompts="v1"))
    with pytest.raises(SystemExit, match="the triage record was made for"):
        run.main("dev")
    # Thresholds chosen on anything but an open role are not among the frozen choices.
    run = FinalRun(tmp_path / "roles", monkeypatch, capsys)
    run.change("triage_pool", lambda record: record.update(fit_role="test"))
    with pytest.raises(SystemExit, match="triage_pool.json holds thresholds chosen on 'test'"):
        run.main("dev")
    run.change("triage_pool", lambda record: record.update(fit_role="dev"))
    with pytest.raises(SystemExit, match="two triage records hold thresholds chosen on dev"):
        run.main("dev")
    assert run.reads == []
    # Both sets or none: leaving one out is not a way to choose between them.
    run = FinalRun(tmp_path / "one set", monkeypatch, capsys)
    with pytest.raises(SystemExit, match="one set of thresholds chosen on each of"):
        run.main("dev", "--triage", str(run.records["triage"]))
    with pytest.raises(SystemExit, match="one set of thresholds chosen on each of"):
        run.main("probe_train", "--triage", str(run.records["triage_pool"]))
    assert run.reads == [] and run.files() == {}
    run = FinalRun(tmp_path / "b", monkeypatch, capsys)
    run.change("retrieval", lambda record: record.update(encoder="other"))
    with pytest.raises(SystemExit, match="made with another encoder"):
        run.main("dev")
    run = FinalRun(tmp_path / "c", monkeypatch, capsys)
    run.change("retrieval", lambda record: record.update(queries_sha256="0" * 64))
    with pytest.raises(SystemExit, match="is not the query set"):
        run.main("dev")
    run = FinalRun(tmp_path / "d", monkeypatch, capsys)
    run.change("retrieval", lambda record: record["settings"].update(ks=[1, 3]))
    with pytest.raises(SystemExit, match="has no k = 50"):
        run.main("dev")
    # A store of other images than the role's is found from the ids, before any label.
    run = FinalRun(tmp_path / "e", monkeypatch, capsys)
    run.shown["dev"]["dev-extra"] = run.shown["dev"]["dev-000"]
    with pytest.raises(SystemExit, match="embeddings of dev do not list the images of that role"):
        run.main("dev")
    assert run.reads == []
    run = FinalRun(tmp_path / "f", monkeypatch, capsys)
    run.rows["dev"]["dev-extra"] = run.rows["dev"]["dev-000"]
    with pytest.raises(SystemExit, match="embeddings and the labels of dev list different"):
        run.main("dev")
    assert run.files() == {}


def committed(dirty: bool | None = False) -> dict[str, object]:
    return {"utc": "2026-01-01T00:00:00+00:00", "git_commit": "c0ffee", "git_dirty": dirty}


UNLOCK = ("--unlock-test", "--purpose", "final numbers")
TEST_READ = ("image_labels", "test", {"unlock_test": True, "purpose": "final numbers"})


def test_the_test_role_is_evaluated_once_after_both_rehearsals_from_a_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = FinalRun(tmp_path, monkeypatch, capsys)
    monkeypatch.setattr(runinfo, "collect", committed)

    def refused(message: str, *arguments: str) -> None:
        with pytest.raises(SystemExit, match=message):
            run.main("test", *arguments)
        # Refused before a label of any role was read, and without a trace of an attempt.
        assert run.reads == []
        assert not list(run.out.glob("final_test*"))

    refused("pass --unlock-test and --purpose")
    refused("pass --unlock-test and --purpose", "--unlock-test")
    refused("pass --unlock-test and --purpose", "--unlock-test", "--purpose", "  ")
    refused("pass --unlock-test and --purpose", "--purpose", "final numbers")
    # The table of labels for the review cannot be written later: no path, no evaluation.
    refused("pass --predictions: the test role is evaluated only once", *UNLOCK)
    # A path in use is not written over, whether a file, a directory or half a table.
    run.predictions.parent.mkdir()
    for in_use in (run.predictions, run.predictions.with_name("predictions.parquet.tmp")):
        in_use.mkdir()
        refused("predictions.parquet exists: give a path that is not in use", *run.locked)
        in_use.rmdir()
        in_use.write_text("something else")
        refused("predictions.parquet exists: give a path that is not in use", *run.locked)
        in_use.unlink()
        # A link that leads nowhere would be written through.
        in_use.symlink_to(tmp_path / "nowhere")
        refused("predictions.parquet exists: give a path that is not in use", *run.locked)
        in_use.unlink()
    run.predictions.parent.rmdir()
    # Inside the repository it has to be a path that git ignores, and so has the name the
    # table is written under first: `*.parquet` is ignored everywhere, `*.parquet.tmp` not.
    reports = run.script.REPO_ROOT / "reports"
    for tracked in (reports / "predictions-of-a-test.table", reports / "predictions.parquet"):
        refused(
            "is not ignored by git: labels do not go there", *UNLOCK, "--predictions", str(tracked)
        )
        assert not tracked.exists()
    ignored = run.script.REPO_ROOT / "artifacts" / "never-made" / "predictions.parquet"
    refused("final_dev.json is missing", *UNLOCK, "--predictions", str(ignored))
    assert not ignored.parent.exists()
    # One directory holds the rehearsals, the marker and the result; no other is accepted.
    refused("writes to .* only", *run.locked, "--out-dir", str(tmp_path / "elsewhere"))
    assert not (tmp_path / "elsewhere").exists()
    refused("final_dev.json is missing: rehearse on dev first", *run.locked)
    run.main("dev")
    run.reads.clear()
    refused("final_probe_train.json is missing: rehearse on probe_train first", *run.locked)
    # The rehearsal of one role does not stand in for the other's.
    (run.out / "final_probe_train.json").write_text((run.out / "final_dev.json").read_text())
    refused("not a passed rehearsal on probe_train", *run.locked)
    run.main("probe_train")
    run.reads.clear()
    # Git has to say that the tree is clean: changes, no answer and no commit all refuse.
    for state in (committed(dirty=True), committed(dirty=None), committed() | {"git_commit": None}):
        monkeypatch.setattr(runinfo, "collect", lambda state=state: state)
        refused("commit the working tree first", *run.locked)
    monkeypatch.setattr(runinfo, "collect", committed)
    # Git is asked about the directory the command runs in.
    with monkeypatch.context() as elsewhere:
        elsewhere.chdir(tmp_path)
        refused("run the evaluation of the test role from", *run.locked)
    # A frozen file that changed after the rehearsals: they no longer speak for this run.
    for name in ("probe.yaml", "lock"):
        before = (tmp_path / name).read_text()
        (tmp_path / name).write_text(before + "# a comment\n")
        refused("rehearse on dev again", *run.locked)
        (tmp_path / name).write_text(before)
    # A rehearsal record that does not say it passed.
    passed = (run.out / "final_probe_train.json").read_text()
    (run.out / "final_probe_train.json").write_text(
        json.dumps(json.loads(passed) | {"rehearsal": None})
    )
    refused("rehearse on probe_train again", *run.locked)
    (run.out / "final_probe_train.json").write_text(passed)
    # A store of other images is found from the ids, which are open.
    extra = run.shown["test"].copy()
    run.shown["test"]["test-extra"] = run.shown["test"]["test-000"]
    refused("embeddings of test do not list the images of that role", *run.locked)
    run.shown["test"] = extra

    # A place that takes no file is found before the labels are read, not when the first
    # result is to be saved: a file is where a directory is to be made, or the directory is
    # there and closed to writing.
    own_cache = tmp_path / "cache" / f"{run.spec.slug}--test"
    for place in (run.predictions.parent, own_cache):
        closed = ["a file in the way"] if os.geteuid() == 0 else ["a file in the way", "closed"]
        for how in closed:
            if how == "closed":
                place.mkdir()
                place.chmod(0o500)
            else:
                place.write_text(how)
            refused(f"no file can be created in .*{re.escape(place.name)}", *run.locked)
            if how == "closed":
                place.chmod(0o700)
                place.rmdir()
            else:
                place.unlink()
            for made in (run.predictions.parent, own_cache):
                if made.is_dir():
                    made.rmdir()

    # Nothing of all these refusals is left behind.
    assert not run.predictions.parent.exists() and not own_cache.exists()

    # Anything under a name this run writes is the trace of an earlier one: the marker, the
    # report, the record, and the names report and record are written under first. A
    # directory or a link that leads nowhere is a trace like a file.
    for name in ("attempt.json", "json", "md", "json.tmp", "md.tmp"):
        trace = run.out / f"final_test.{name}"
        for kind in ("directory", "link"):
            trace.mkdir() if kind == "directory" else trace.symlink_to(tmp_path / "nowhere")
            with pytest.raises(SystemExit, match="was started before"):
                run.main("test", *run.locked)
            assert run.reads == []
            trace.rmdir() if kind == "directory" else trace.unlink()
    assert not run.predictions.parent.exists() and not own_cache.exists()

    # What would keep the loader from handing out the labels is found before the marker is
    # left: a store that does not name the file, a file that does not open, a log that
    # takes no entry.
    def kept_from_the_labels(message: str) -> None:
        refused(f"the labels of test would not be handed out: .*{message}", *run.locked)
        assert run.log.read_text().count("\n") == 1

    listed = run.store_manifest.read_text()
    run.store_manifest.unlink()
    kept_from_the_labels("store.json does not list the files of a complete build")
    run.store_manifest.write_text("{}")
    kept_from_the_labels("store.json does not list the files of a complete build")
    run.store_manifest.write_text(json.dumps({"files": {"image_labels/dev.parquet": "a digest"}}))
    kept_from_the_labels("test.parquet is not a file of the last complete build")
    run.store_manifest.write_text(listed)
    run.label_file.unlink()
    kept_from_the_labels("test.parquet cannot be opened")
    run.label_file.mkdir()
    kept_from_the_labels("test.parquet cannot be opened")
    run.label_file.rmdir()
    run.label_file.write_bytes(b"never parsed")
    if os.geteuid() != 0:
        run.log.chmod(0o400)
        kept_from_the_labels("access_log.jsonl takes no entry")
        run.log.chmod(0o600)
    # A log that is not there yet has to be one that can be made, and is not made by asking.
    check = run.script.kept_from_the_labels
    assert check("test", run.labels_dir, tmp_path / "new" / "log.jsonl") is None
    assert not (tmp_path / "new" / "log.jsonl").exists()
    in_a_file = check("test", run.labels_dir, run.label_file / "log.jsonl")
    assert in_a_file is not None and "log.jsonl cannot be created" in in_a_file
    assert check("test", run.labels_dir, run.log) is None
    assert run.reads == []
    for made in (run.predictions.parent, own_cache):
        made.rmdir()
    dev_cache = run.cache()
    predictions = run.predictions
    out = run.main("test", *run.locked)
    assert "9 probes fitted" in out
    assert run.reads == [("image_labels", "probe_train", {}), TEST_READ]
    # The probes of the dev role are where they were; the test role has its own.
    after = run.cache()
    assert {p: after[p] for p in dev_cache} == dev_cache
    own = tmp_path / "cache" / f"{run.spec.slug}--test"
    assert sorted(set(after) - set(dev_cache)) == sorted(p for p in own.rglob("*") if p.is_file())
    assert len(set(after) - set(dev_cache)) == 9

    record = run.record("test")
    assert record["rehearsal"] is None and record["run"] == committed()
    assert record["frozen"] == run.record("dev")["frozen"]
    assert record["access_log_before"] == [
        {"utc": "2026-01-01T00:00:00+00:00", "kind": "objects", "purpose": "A count."}
    ]
    attempt = json.loads((run.out / "final_test.attempt.json").read_text())
    assert (attempt["purpose"], attempt["git_commit"]) == ("final numbers", "c0ffee")
    weather = record["labels"]["weather"]  # type: ignore[index]
    # Every third label is wrong on this role.
    assert weather["zero_shot"]["accuracy"] == pytest.approx(2 / 3)
    by_rule = {(r["target"], r["rule"]): r for r in weather["triage"]["chosen_on"]["dev"]}
    # The threshold that accepted everything on dev, where 75% were right, accepts
    # everything here too, and 128 of 192 is short of the 70% it was chosen for.
    whole = by_rule[(0.7, "single")]["outcome"]
    assert (whole["n"], whole["accepted"], whole["correct"]) == (192, 192, 128)
    # Per class at 90%: dev had three classes without a wrong label. Here the labels of one
    # of them are all wrong, and the rule accepts them as before.
    per_class = by_rule[(0.9, "per_class")]
    assert (per_class["outcome"]["accepted"], per_class["outcome"]["correct"]) == (96, 64)
    accepted = {name: (o["accepted"], o["correct"]) for name, o in per_class["by_class"].items()}
    assert sorted(accepted.values()) == [(0, 0), (0, 0), (0, 0), (32, 0), (32, 32), (32, 32)]
    # The second set was chosen on the 216 labels of the training pool. Its guarded rule
    # found 36 right labels out of 36 enough for 90% (lower bound 0.930) where 24 out of 24
    # on dev were not (0.899), so on this role the two sets accept different labels.
    guarded = {
        chosen_on: next(
            r["outcome"] for r in rules if (r["target"], r["rule"]) == (0.9, "per_class_guarded")
        )
        for chosen_on, rules in weather["triage"]["chosen_on"].items()
    }
    assert {k: (o["accepted"], o["correct"]) for k, o in guarded.items()} == {
        "dev": (0, 0),
        "probe_train": (96, 64),
    }
    # Scored in parts of the size of the dev pool.
    assert record["retrieval"]["roles"]["test"]["queries"]["snow"]["subsets"]["size"] == 144  # type: ignore[index]
    assert record["probes"]["weather"]["all"]["labels_used"] == 216  # type: ignore[index]

    text = (run.out / "final_test.md").read_text()
    assert "This run chose no prompt, scale, threshold or query" in text
    # The strength of a probe is chosen during the run, inside the training-pool labels.
    assert "by cross-validation inside the `probe_train` labels" in text
    assert "entries written after the fact to disclose earlier exposure" in text
    # Two sets, neither of them the one to use.
    assert "2 sets of thresholds are applied" in text
    assert "none was named beforehand as the one to use" in text
    dev_count = run.record("dev")["rehearsal"]["values_compared"]  # type: ignore[index]
    assert f"on `dev`, {dev_count:,} recorded values" in text and "on `probe_train`, " in text
    # What the access log held before this run, entry by entry.
    assert "| 2026-01-01T00:00:00+00:00 | objects | A count. |" in text
    assert "- Code: commit `c0ffee`." in text
    assert "| weather | `dev` | 70% | one threshold, plain | 100.00 | 66.67" in text
    assert "| weather | `probe_train` | 70% | one threshold, plain | 100.00 | 66.67" in text
    assert "missed, not shown" in text
    assert "show how the rules were fitted" not in text

    table = pq.read_table(predictions)
    assert table.num_rows == 3 * 192
    first = table.slice(0, 1).to_pylist()[0]
    assert (first["image_id"], first["label_type"]) == ("test-000", "weather")
    assert first["truth"] == run.rows["test"]["test-000"][0]
    assert first["predicted"] == run.shown["test"]["test-000"][0]

    # A second evaluation is refused, again before any label is read. Each of the three
    # files it left is enough on its own.
    run.reads.clear()
    left = {p: p.read_bytes() for p in run.out.glob("final_test*")}
    assert len(left) == 3
    for kept in left:
        for path in left:
            if path != kept:
                path.unlink()
        with pytest.raises(SystemExit, match="was started before"):
            run.main("test", *UNLOCK, "--predictions", str(tmp_path / "second.parquet"))
        assert run.reads == []
        for path, content in left.items():
            path.write_bytes(content)
    # With the table of the first evaluation in the way, the same command stops even earlier.
    with pytest.raises(SystemExit, match="exists: give a path that is not in use"):
        run.main("test", *run.locked)
    assert run.reads == [] and not (tmp_path / "second.parquet").exists()


def test_an_evaluation_that_fails_after_the_labels_were_read_blocks_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = FinalRun(tmp_path, monkeypatch, capsys)
    monkeypatch.setattr(runinfo, "collect", committed)
    run.main("dev")
    run.main("probe_train")
    run.reads.clear()

    def broken(*_: object, **__: object) -> None:
        raise RuntimeError("out of memory")

    with monkeypatch.context() as failing:
        failing.setattr(run.script.retrieval_evaluate, "run", broken)
        with pytest.raises(RuntimeError, match="out of memory"):
            run.main("test", *run.locked)
    # The labels were read, and no result came of it.
    assert run.reads == [("image_labels", "probe_train", {}), TEST_READ]
    assert [p.name for p in run.out.glob("final_test*")] == ["final_test.attempt.json"]
    assert not run.predictions.exists()
    # The code works again, and the next run still stops: it would be a second read.
    run.reads.clear()
    with pytest.raises(SystemExit, match="final_test.attempt.json exists: an evaluation .* was"):
        run.main("test", *run.locked)
    assert run.reads == []


def test_of_two_evaluations_started_together_only_one_reads_the_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run = FinalRun(tmp_path, monkeypatch, capsys)
    monkeypatch.setattr(runinfo, "collect", committed)
    run.main("dev")
    run.main("probe_train")
    run.reads.clear()
    marker = run.out / "final_test.attempt.json"
    reached: list[str] = []

    def as_another_gets_there(file: Any, *args: Any, **kwargs: Any) -> Any:
        # Whenever this run looked, there was no marker. The other run creates it at the
        # moment this one is about to: looking once more and then writing would not tell
        # the two apart; only a creation that fails if the file is there does.
        if isinstance(file, str | Path) and Path(file) == marker and not reached:
            reached.append("the marker")
            marker.write_text("the other run")
        return open(file, *args, **kwargs)

    monkeypatch.setattr(run.script, "open", as_another_gets_there, raising=False)
    with pytest.raises(SystemExit, match="another evaluation has started"):
        run.main("test", *run.locked)
    assert reached == ["the marker"]
    # This run read no test label and did not touch the other's marker.
    assert run.reads == [("image_labels", "probe_train", {})]
    assert marker.read_text() == "the other run"
    assert [p.name for p in run.out.glob("final_test*")] == ["final_test.attempt.json"]


def test_a_role_smaller_than_dev_is_evaluated_without_parts_of_that_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Nothing about the labels of the locked role is known beforehand, so nothing about
    # them may stop the run after they were read: here its pools are smaller than dev's.
    run = FinalRun(tmp_path, monkeypatch, capsys, test_images=96)
    monkeypatch.setattr(runinfo, "collect", committed)
    run.main("dev")
    run.main("probe_train")
    run.main("test", *run.locked)
    record = run.record("test")
    queries_scored = record["retrieval"]["roles"]["test"]["queries"]  # type: ignore[index]
    assert queries_scored["snow"]["n"] == 96 and queries_scored["snow"]["subsets"] is None
    # The counts and their ranges are there all the same.
    assert queries_scored["snow"]["n_relevant"] > 3 and queries_scored["snow"]["at"]
    text = (run.out / "final_test.md").read_text()
    assert "the pool of this role is smaller than the pool of `dev`" in text
    assert "`snow`" in text.split("the pool of this role is smaller")[0].splitlines()[-1]
