import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from dsm.calib import temperature
from dsm.triage import evaluate, figure, policy, report
from tests.test_calibration import CalibrationRun
from tests.test_tuning import load_script

Z95 = policy.z_two_sided(0.95)


def test_normal_quantiles() -> None:
    assert Z95 == pytest.approx(1.959964, abs=1e-6)
    assert policy.z_one_sided(0.95) == pytest.approx(1.644854, abs=1e-6)
    for bad in (0.5, 1.0, 0.2):
        with pytest.raises(ValueError, match="between 0.5 and 1"):
            policy.z_one_sided(bad)
    with pytest.raises(ValueError, match="between 0 and 1"):
        policy.z_two_sided(1.0)


def test_wilson_interval_by_hand() -> None:
    # 8 of 10 at 1.96 standard errors; the textbook value is 0.4902 to 0.9433.
    low, high = policy.wilson_interval(8, 10, Z95)
    assert (float(low), float(high)) == pytest.approx((0.49016, 0.94331), abs=1e-4)
    # All right: the lower end is n / (n + z^2), not 1. Ten right labels do not show 99%.
    low, high = policy.wilson_interval(10, 10, Z95)
    assert float(low) == pytest.approx(10 / (10 + Z95**2)) and float(high) == 1.0
    # No labels: nothing is known.
    low, high = policy.wilson_interval(0, 0, Z95)
    assert (float(low), float(high)) == (0.0, 1.0)
    # Vectorised, and more labels at the same share give a narrower interval.
    low, high = policy.wilson_interval(np.array([9, 900]), np.array([10, 1000]), Z95)
    assert low[0] < low[1] < 0.9 < high[1] < high[0]
    with pytest.raises(ValueError, match="successes <= n"):
        policy.wilson_interval(3, 2, Z95)


def test_curve_has_one_entry_per_distinct_confidence() -> None:
    confidence = np.array([0.9, 0.5, 0.9, 0.7, 0.5, 0.5])
    correct = np.array([True, False, False, True, True, False])
    curve = policy.acceptance_curve(confidence, correct)
    assert curve.thresholds.tolist() == [0.9, 0.7, 0.5]
    assert curve.accepted.tolist() == [2, 3, 6]  # tied labels are accepted together
    assert curve.correct.tolist() == [1, 2, 3]
    empty = policy.acceptance_curve(np.array([]), np.array([], dtype=bool))
    assert len(empty.thresholds) == 0 and policy.choose_threshold(empty, 0.9) == math.inf
    with pytest.raises(ValueError, match="differ in length"):
        policy.acceptance_curve(confidence, correct[:3])


def test_threshold_is_the_lowest_one_that_reaches_the_target() -> None:
    # Accuracy by threshold: 1/1, 1/2, 2/3, 3/4, 4/5, 4/6. Not monotone: 0.9 alone passes
    # 75%, the next two thresholds fail, and 0.6 and 0.5 pass again. The lowest wins.
    confidence = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    correct = np.array([True, False, True, True, True, False])
    curve = policy.acceptance_curve(confidence, correct)
    assert policy.choose_threshold(curve, 0.75) == 0.5
    assert policy.choose_threshold(curve, 0.8) == 0.5
    assert policy.choose_threshold(curve, 0.81) == 0.9
    assert policy.choose_threshold(curve, 0.5) == 0.4
    with pytest.raises(ValueError, match="target"):
        policy.choose_threshold(curve, 0.0)
    all_wrong = policy.acceptance_curve(confidence, np.zeros(6, dtype=bool))
    assert policy.choose_threshold(all_wrong, 0.5) == math.inf


def test_guarded_threshold_needs_enough_labels_not_just_a_high_share() -> None:
    # 20 labels that are all right, then 180 of which 171 are right (95%).
    confidence = np.r_[np.full(20, 0.99), np.linspace(0.9, 0.5, 180)]
    correct = np.r_[np.ones(20, dtype=bool), np.arange(180) % 20 != 0]
    curve = policy.acceptance_curve(confidence, correct)
    z = policy.z_one_sided(0.95)
    # Plain: the observed accuracy stays at or above 95% all the way down.
    assert policy.choose_threshold(curve, 0.95) == 0.5
    # Guarded at 90%: passes once there are enough labels; 20 of 20 alone would not (0.881).
    assert float(policy.wilson_interval(20, 20, z)[0]) < 0.9
    guarded = policy.choose_threshold(curve, 0.9, guard_z=z)
    assert guarded == 0.5
    # Guarded at 95%: 191 of 200 is 95.5%, whose lower bound is below 95%. Nothing passes.
    assert policy.choose_threshold(curve, 0.95, guard_z=z) == math.inf


def labels_of(classes: list[tuple[int, int]], seed: int = 0) -> evaluate.Labels:
    """Labels of class ``k`` with ``classes[k] = (count, number right)``: the right ones get
    the higher confidences, spread between 0.5 and 1."""
    rng = np.random.default_rng(seed)
    confidence, predicted, correct = [], [], []
    for k, (count, right) in enumerate(classes):
        confidence.append(np.sort(rng.uniform(0.5, 1.0, size=count))[::-1])
        predicted.append(np.full(count, k))
        correct.append(np.arange(count) < right)
    return evaluate.Labels(
        np.concatenate(confidence), np.concatenate(predicted), np.concatenate(correct)
    )


def test_per_class_thresholds_hold_every_class_to_the_target() -> None:
    # Class 0: 100 labels, 95 right. Class 1: 100 labels, 40 right. In each class the right
    # ones are the most confident, so a class reaches 90% by cutting off its own tail.
    labels = labels_of([(100, 95), (100, 40)])
    single = policy.fit_policy(
        labels.confidence, labels.predicted, labels.correct, 2,
        target=0.9, per_class=False, guard_z=None,
    )  # fmt: skip
    per_class = policy.fit_policy(
        labels.confidence, labels.predicted, labels.correct, 2,
        target=0.9, per_class=True, guard_z=None,
    )  # fmt: skip
    assert single.thresholds[0] == single.thresholds[1] and not single.per_class
    assert per_class.thresholds[0] < per_class.thresholds[1]
    accepted = per_class.accepts(labels.confidence, labels.predicted)
    by_class = policy.outcomes_by_class(accepted, labels.predicted, labels.correct, 2, Z95)
    # Class 0 keeps all 100 (95% right); class 1 keeps its 40 right ones and 4 wrong (90.9%).
    assert [(o.n, o.accepted, o.correct) for o in by_class] == [(100, 100, 95), (100, 44, 40)]
    assert all(o.accuracy >= 0.9 for o in by_class)
    whole = policy.outcome(accepted, labels.correct, Z95)
    assert (whole.n, whole.accepted, whole.correct) == (200, 144, 135)
    assert whole.coverage == 0.72 and whole.accuracy == 135 / 144
    low, high = whole.interval
    assert low < whole.accuracy < high


def test_a_class_without_a_passing_threshold_accepts_nothing() -> None:
    labels = labels_of([(50, 50), (50, 0)])
    rule = policy.fit_policy(
        labels.confidence, labels.predicted, labels.correct, 3,
        target=0.9, per_class=True, guard_z=None,
    )  # fmt: skip
    # Class 1 is always wrong, class 2 was never predicted.
    assert rule.thresholds[1] == rule.thresholds[2] == math.inf
    accepted = rule.accepts(labels.confidence, labels.predicted)
    assert accepted[:50].all() and not accepted[50:].any()
    nothing = policy.outcome(np.zeros(4, dtype=bool), np.ones(4, dtype=bool), Z95)
    assert nothing.accepted == 0 and math.isnan(nothing.accuracy) and nothing.coverage == 0.0
    assert nothing.interval == (0.0, 1.0)


SETTINGS = evaluate.Settings(targets=(0.8, 0.9))


def test_run_fits_on_one_set_and_measures_on_both() -> None:
    fit = labels_of([(400, 380), (400, 200)], seed=1)
    check = labels_of([(600, 540), (600, 330)], seed=2)
    result = evaluate.run(fit, ("a", "b"), SETTINGS, check=check)
    assert list(result.results) == [(t, name) for t in (0.8, 0.9) for name in evaluate.RULES]
    assert (result.accept_all_fit.n, result.accept_all_fit.correct) == (800, 580)
    assert result.accept_all_check is not None and result.accept_all_check.correct == 870
    for (target, name), rule in result.results.items():
        per_class, guarded = evaluate.RULES[name]
        assert (rule.policy.per_class, rule.policy.guarded) == (per_class, guarded)
        assert rule.policy.target == target and rule.check is not None
        # Measured with the thresholds chosen on ``fit``, on each set's own labels.
        on_fit = rule.policy.accepts(fit.confidence, fit.predicted)
        on_check = rule.policy.accepts(check.confidence, check.predicted)
        assert (rule.fit.accepted, rule.fit.correct) == (on_fit.sum(), (on_fit & fit.correct).sum())
        assert rule.check.accepted == on_check.sum()
        assert rule.check.correct == (on_check & check.correct).sum()
        assert rule.check_by_class is not None
        assert sum(o.accepted for o in rule.check_by_class) == rule.check.accepted
        if rule.fit.accepted:
            assert rule.fit.accuracy >= target  # every rule reaches the target where it was fitted
    for target in (0.8, 0.9):
        plain = result.results[(target, "per_class")]
        guarded = result.results[(target, "per_class_guarded")]
        assert guarded.fit.accepted < plain.fit.accepted  # the guard costs coverage
        assert all(
            g >= p for g, p in zip(guarded.policy.thresholds, plain.policy.thresholds, strict=True)
        )
    alone = evaluate.run(fit, ("a", "b"), SETTINGS)
    assert alone.check_curve is None and alone.accept_all_check is None
    assert all(rule.check is None for rule in alone.results.values())


def test_settings_and_labels_are_checked() -> None:
    for bad in ((), (0.9, 0.8), (0.9, 0.9), (0.9, 1.0)):
        with pytest.raises(ValueError, match="targets"):
            evaluate.Settings(targets=bad)
    with pytest.raises(ValueError, match="between 0.5 and 1"):
        evaluate.Settings(targets=(0.9,), guard_level=0.4)
    with pytest.raises(ValueError, match="differ in length"):
        evaluate.Labels(np.zeros(3), np.zeros(2, dtype=int), np.zeros(3, dtype=bool))


def test_verdict_reads_the_interval_against_the_target() -> None:
    def made(accepted: int, correct: int) -> policy.Outcome:
        low, high = policy.wilson_interval(correct, accepted, Z95)
        return policy.Outcome(1000, accepted, correct, (float(low), float(high)))

    assert report.verdict(made(0, 0), 0.9) == "nothing accepted"
    assert report.verdict(made(1000, 950), 0.9) == "above"
    assert report.verdict(made(1000, 850), 0.9) == "below"
    assert report.verdict(made(50, 46), 0.9) == "reached, not shown"
    assert report.verdict(made(50, 44), 0.9) == "missed, not shown"


def test_report_and_record_state_every_rule_and_threshold() -> None:
    fit = labels_of([(400, 380), (400, 200)], seed=1)
    check = labels_of([(600, 540), (600, 330)], seed=2)
    results = {"weather": evaluate.run(fit, ("a", "b"), SETTINGS, check=check)}
    # The same labels with other confidences stand in for another scale: the wrong labels
    # of class b now rank above its right ones, so its thresholds move.
    other_fit = evaluate.Labels(1.5 - fit.confidence, fit.predicted, fit.correct)
    other_check = evaluate.Labels(1.5 - check.confidence, check.predicted, check.correct)
    effects = {
        "weather": evaluate.compare_scales(
            results["weather"], check, other_fit, other_check, SETTINGS
        )
    }
    text = report.render(
        results,
        SETTINGS,
        model_id="model",
        prompt_version="v9",
        scales={"weather": 80.0},
        fit_role="dev",
        check_role="probe_train",
        n_undefined={"weather": (7, 9)},
        native_scale=100.0,
        scale_effects=effects,
        figure="figures/t.png",
        figure_min_accepted=50,
        notes=["A note from the config."],
    )
    for name in report.RULE_NAMES.values():
        assert f"| 80 | {name} |" in text and f"| 90 | {name} |" in text
    assert "weather 80.00" in text and "weather: 7 of `dev`, 9 of `probe_train`" in text
    assert (
        "accuracy 72.50% on `dev` (800 labels) and 72.50% on `probe_train` (1,200 labels)" in text
    )
    assert "](figures/t.png)" in text and "- A note from the config." in text
    rule = results["weather"].results[(0.9, "per_class_guarded")]
    assert rule.check is not None and rule.check_by_class is not None
    assert f"| {rule.policy.thresholds[0]:.3f} | {rule.check_by_class[0].accepted:,} |" in text
    # The overview counts label type and target pairs per rule.
    plain = [r.check for (_, n), r in results["weather"].results.items() if n == "per_class"]
    assert (
        f"| per class, plain | 2 | {sum(c is not None and c.accepted > 0 for c in plain)} |" in text
    )

    # The comparison with the other scale: one row per rule that accepts under either.
    effect = effects["weather"][(0.9, "per_class_guarded")]
    assert effect.decided_differently > 0
    assert "## Does the fitted scale change what is accepted?" in text
    assert "with the encoder's own scale (100)" in text
    assert (
        f"| weather | 90 | per class, guarded | {100 * rule.check.coverage:.2f} | "
        f"{100 * effect.check.coverage:.2f} | {100 * rule.check.accuracy:.2f} | "
        f"{100 * effect.check.accuracy:.2f} | {effect.decided_differently:,} | "
        f"{100 * effect.decided_differently / 1200:.2f} |"
    ) in text
    assert "does not change the order" not in text

    record = report.summarise(
        results,
        SETTINGS,
        {"weather": 80.0},
        model_id="model",
        prompt_version="v9",
        native_scale=100.0,
        scale_effects=effects,
        fit_role="dev",
        check_role="probe_train",
    )
    assert (record["encoder"], record["prompts"], record["native_scale"]) == ("model", "v9", 100.0)
    # The record says which labels chose its thresholds; the final evaluation goes by that.
    assert (record["fit_role"], record["check_role"]) == ("dev", "probe_train")
    assert record["settings"] == {
        "targets": [0.8, 0.9],
        "guard_level": 0.95,
        "interval_level": 0.95,
    }
    rules = record["weather"]["rules"]  # type: ignore[index]
    assert [(r["target"], r["rule"]) for r in rules] == list(results["weather"].results)
    stored = next(r for r in rules if (r["target"], r["rule"]) == (0.9, "per_class_guarded"))
    assert stored["thresholds"] == {
        name: None if math.isinf(value) else value
        for name, value in zip(("a", "b"), rule.policy.thresholds, strict=True)
    }
    assert stored["check"]["accepted"] == rule.check.accepted
    assert stored["encoder_scale"] == {
        "check": {
            "n": 1200,
            "accepted": effect.check.accepted,
            "correct": effect.check.correct,
            "interval": list(effect.check.interval),
        },
        "decided_differently": effect.decided_differently,
    }

    # A class with no passing threshold is stored as null, and nothing in the record needs
    # the non-standard Infinity or NaN.
    none_right = labels_of([(400, 380), (400, 0)], seed=1)
    abstaining = {"weather": evaluate.run(none_right, ("a", "b"), SETTINGS, check=none_right)}
    same = {
        "weather": evaluate.compare_scales(
            abstaining["weather"], none_right, none_right, none_right, SETTINGS
        )
    }
    assert all(e.decided_differently == 0 for e in same["weather"].values())
    record = report.summarise(
        abstaining,
        SETTINGS,
        {"weather": 80.0},
        model_id="model",
        prompt_version="v9",
        native_scale=100.0,
        scale_effects=same,
        fit_role="dev",
        check_role="probe_train",
    )
    written = json.loads(json.dumps(record, allow_nan=False))
    by_rule = {(r["target"], r["rule"]): r for r in written["weather"]["rules"]}
    assert by_rule[(0.9, "per_class")]["thresholds"]["b"] is None
    assert by_rule[(0.9, "per_class")]["thresholds"]["a"] is not None


def test_figure_is_written_and_refuses_what_it_cannot_draw(tmp_path: Path) -> None:
    fit = labels_of([(400, 380), (400, 200)], seed=1)
    curve = policy.acceptance_curve(fit.confidence, fit.correct)
    panels = {
        "one": figure.Panel({"a": curve, "b": curve}, [(0.4, 0.95)], "marked"),
        "two": figure.Panel({"a": curve}, [], "marked"),
    }
    path = tmp_path / "deep" / "triage.png"
    figure.triage_figure(panels, path, title="t", targets=(0.8, 0.9))
    first = path.read_bytes()
    assert first.startswith(b"\x89PNG")
    figure.triage_figure(panels, path, title="t", targets=(0.8, 0.9))
    assert path.read_bytes() == first
    too_many = {"one": figure.Panel({"a": curve, "b": curve, "c": curve}, [], "m")}
    with pytest.raises(ValueError, match="one to 2 curves"):
        figure.triage_figure(too_many, path, title="t", targets=(0.9,))


class TriageRun(CalibrationRun):
    """The calibration fixture plus the record of fitted scales and the triage settings."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        super().__init__(tmp_path, monkeypatch)
        (tmp_path / "calibration.json").write_text(
            json.dumps(self.calibration(self.spec.model_id, "v0", scale=10.0))
        )
        (tmp_path / "triage.yaml").write_text(
            yaml.safe_dump(
                {
                    "targets": [0.7, 0.9],
                    "guard_level": 0.95,
                    "interval_level": 0.95,
                    "notes": ["How the settings came about."],
                }
            )
        )
        self.command = [
            *("--encoder", str(tmp_path / "embed.yaml")),
            *("--labeling", str(tmp_path / "labeling.yaml")),
            *("--config", str(tmp_path / "triage.yaml")),
            *("--calibration", str(tmp_path / "calibration.json")),
            *("--embeddings-root", str(tmp_path / "embeddings")),
            *("--text-root", str(tmp_path / "text")),
            *("--report", str(self.out / "triage.md")),
            *("--metrics", str(self.out / "triage.json")),
            *("--figure", str(self.out / "figures" / "triage.png")),
        ]
        self.script = load_script("triage")

    @staticmethod
    def calibration(encoder: str, prompts: str, *, scale: float) -> dict[str, object]:
        """What the triage reads from the calibration record."""
        scales = {t: {"scale": scale} for t in ("weather", "timeofday", "scene")}
        return {
            "encoder": encoder,
            "prompts": prompts,
            "settings": {"native_scale": 100.0},
        } | scales


def test_triage_script_reads_dev_and_training_labels_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = TriageRun(tmp_path, monkeypatch)
    run.script.main(run.command)
    assert run.reads == [("image_labels", "dev", {}), ("image_labels", "probe_train", {})]
    record = json.loads((run.out / "triage.json").read_text())
    assert record["scales"] == {"weather": 10.0, "timeofday": 10.0, "scene": 10.0}
    # Every label has the same confidence and three in four are right. The plain rule at 70%
    # accepts all of them; the guarded one does not (144 labels do not show 70% from 75%);
    # at 90% nothing can be accepted.
    by_rule = {(r["target"], r["rule"]): r for r in record["weather"]["rules"]}
    whole = by_rule[(0.7, "single")]["fit"]
    assert (whole["n"], whole["accepted"], whole["correct"]) == (144, 144, 108)
    # The two-sided 95% Wilson interval of 108 right out of 144, worked out separately.
    assert whole["interval"] == pytest.approx([0.67340, 0.81360], abs=1e-5)
    assert (record["encoder"], record["prompts"]) == (run.spec.model_id, "v0")
    assert record["native_scale"] == 100.0
    # Every image of this fixture has the same score gaps, so all confidences are equal under
    # any scale and the scale decides nothing here.
    for rule in record["weather"]["rules"]:
        assert rule["encoder_scale"]["decided_differently"] == 0
        assert rule["encoder_scale"]["check"]["accepted"] == rule["check"]["accepted"]
    assert by_rule[(0.7, "single")]["check"]["accepted"] == 216
    assert by_rule[(0.7, "single_guarded")]["fit"]["accepted"] == 0
    assert set(by_rule[(0.7, "single_guarded")]["thresholds"].values()) == {None}
    # At 90% no single threshold works. Three of the six weather classes carry no wrong label
    # (the mislabeled images are every fourth one, which never falls on an odd class), so
    # the plain per-class rule accepts exactly their 3 x 24 labels. The guarded one does
    # not: 24 right out of 24 has a lower bound of 0.899.
    assert by_rule[(0.9, "single")]["fit"]["accepted"] == 0
    assert by_rule[(0.9, "single_guarded")]["check"]["accepted"] == 0
    per_class = by_rule[(0.9, "per_class")]
    assert (per_class["fit"]["accepted"], per_class["fit"]["correct"]) == (72, 72)
    assert (per_class["check"]["accepted"], per_class["check"]["correct"]) == (108, 108)
    assert sum(value is None for value in per_class["thresholds"].values()) == 3
    assert by_rule[(0.9, "per_class_guarded")]["fit"]["accepted"] == 0
    text = (run.out / "triage.md").read_text()
    assert "](figures/triage.png)" in text and "- How the settings came about." in text
    first = {p.name: p.read_bytes() for p in sorted(run.out.rglob("*")) if p.is_file()}
    assert sorted(first) == ["triage.json", "triage.md", "triage.png"]
    run.script.main(run.command)
    assert {p.name: p.read_bytes() for p in sorted(run.out.rglob("*")) if p.is_file()} == first


def test_triage_roles_come_from_the_config_and_are_open_and_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = TriageRun(tmp_path, monkeypatch)
    run.script.main(run.command)
    first = json.loads((run.out / "triage.json").read_text())
    # Without a word in the config: chosen on dev, checked on the training pool.
    assert (first["fit_role"], first["check_role"]) == ("dev", "probe_train")
    config = tmp_path / "triage.yaml"
    settings = yaml.safe_load(config.read_text())

    def with_roles(fit_role: str, check_role: str) -> None:
        config.write_text(
            yaml.safe_dump(settings | {"fit_role": fit_role, "check_role": check_role})
        )
        run.reads.clear()
        run.script.main(run.command)

    with_roles("probe_train", "dev")
    assert run.reads == [("image_labels", "probe_train", {}), ("image_labels", "dev", {})]
    swapped = json.loads((run.out / "triage.json").read_text())
    assert (swapped["fit_role"], swapped["check_role"]) == ("probe_train", "dev")
    # Accepting everything is the same count whichever role chose the thresholds.
    assert swapped["weather"]["accept_all_fit"] == first["weather"]["accept_all_check"]
    by_rule = {(r["target"], r["rule"]): r for r in swapped["weather"]["rules"]}
    # 36 right labels out of 36 in a class of the pool have a lower bound of 0.930, enough
    # for 90%, where the 24 out of 24 of dev (0.899) were not.
    guarded = by_rule[(0.9, "per_class_guarded")]
    assert (guarded["fit"]["accepted"], guarded["check"]["accepted"]) == (108, 72)
    text = (run.out / "triage.md").read_text()
    assert "Thresholds were chosen on the `probe_train` role" in text
    # The role the thresholds are checked on is the one everything else was tuned on.
    assert "with a model that was tuned on those images" in text
    before = (run.out / "triage.json").read_bytes()
    for roles in (("dev", "dev"), ("dev", "test"), ("test", "probe_train")):
        with pytest.raises(SystemExit, match="chosen on one open role and checked on another"):
            with_roles(*roles)
        assert run.reads == []
    assert (run.out / "triage.json").read_bytes() == before


def test_triage_refuses_scales_fitted_for_other_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = TriageRun(tmp_path, monkeypatch)
    for encoder, prompts in ((run.spec.model_id, "v1"), ("another:encoder", "v0")):
        (tmp_path / "calibration.json").write_text(
            json.dumps(run.calibration(encoder, prompts, scale=10.0))
        )
        with pytest.raises(SystemExit, match="holds scales fitted for"):
            run.script.main(run.command)
    # A record written before the scores were named is refused as well.
    (tmp_path / "calibration.json").write_text(
        json.dumps({t: {"scale": 10.0} for t in ("weather", "timeofday", "scene")})
    )
    with pytest.raises(SystemExit, match="holds scales fitted for"):
        run.script.main(run.command)
    assert not run.out.exists()


def test_a_scale_can_change_which_labels_are_accepted() -> None:
    # With three classes the top confidence depends on all the scores of an image. The first
    # image has one close rival, the second two rivals a little further away: at scale 100
    # the first is the more confident one, at 107.45 the second.
    scores = np.array([[0.0, -0.01, -0.08], [0.0, -0.0167, -0.0167]])
    at_100 = np.exp(temperature.log_probabilities(scores, 100.0)).max(axis=1)
    at_107 = np.exp(temperature.log_probabilities(scores, 107.45)).max(axis=1)
    assert at_100 == pytest.approx([0.73088, 0.72648], abs=1e-5)
    assert at_107 == pytest.approx([0.74535, 0.75050], abs=1e-5)
    assert at_100[0] > at_100[1] and at_107[0] < at_107[1]

    # Thresholds come from a fit set of forty right labels of a third kind, whose confidence
    # lies between the two at either scale, and forty wrong labels far below.
    fit_scores = np.tile([[0.0, -0.0112, -0.031], [0.0, -0.001, -0.001]], (40, 1))

    def labels(rows: np.ndarray, scale: float, correct: list[bool]) -> evaluate.Labels:
        confidence = np.exp(temperature.log_probabilities(rows, scale)).max(axis=1)
        return evaluate.Labels(
            confidence, np.zeros(len(rows), dtype=int), np.resize(correct, len(rows))
        )

    settings = evaluate.Settings(targets=(0.9,))
    classes = ("a", "b", "c")
    runs = {
        scale: evaluate.run(
            labels(fit_scores, scale, [True, False]),
            classes,
            settings,
            check=labels(scores, scale, [True, True]),
        )
        for scale in (100.0, 107.45)
    }
    # Each scale accepts one of the two images, and not the same one: equal counts, other
    # labels.
    masks = {}
    for scale, result in runs.items():
        rule = result.results[(0.9, "single")]
        assert rule.fit.accepted == 40 and rule.fit.correct == 40
        check = labels(scores, scale, [True, True])
        masks[scale] = rule.policy.accepts(check.confidence, check.predicted).tolist()
    assert masks == {100.0: [True, False], 107.45: [False, True]}
    effects = evaluate.compare_scales(
        runs[100.0],
        labels(scores, 100.0, [True, True]),
        labels(fit_scores, 107.45, [True, False]),
        labels(scores, 107.45, [True, True]),
        settings,
    )
    for name in ("single", "per_class"):
        assert effects[(0.9, name)].check.accepted == 1
        assert effects[(0.9, name)].decided_differently == 2
    # Comparing a scale with itself changes nothing.
    again = evaluate.compare_scales(
        runs[100.0],
        labels(scores, 100.0, [True, True]),
        labels(fit_scores, 100.0, [True, False]),
        labels(scores, 100.0, [True, True]),
        settings,
    )
    assert {e.decided_differently for e in again.values()} == {0}
    # The two scales must describe the same labels.
    moved = labels(scores, 107.45, [True, True])
    moved = evaluate.Labels(moved.confidence, np.ones(2, dtype=int), moved.correct)
    with pytest.raises(ValueError):
        evaluate.compare_scales(
            runs[100.0],
            labels(scores, 100.0, [True, True]),
            labels(fit_scores, 107.45, [True, False]),
            moved,
            settings,
        )
