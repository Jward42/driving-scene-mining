import json
import math
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import yaml

from dsm.calib import evaluate, figure, report, temperature
from dsm.data import splits
from dsm.embed import store
from dsm.embed.spec import ModelSpec
from dsm.label.prompts import LABEL_TYPES, scoreable_classes
from dsm.label.zeroshot import predict, probabilities
from tests.test_selection import DIM, image_for, text_path
from tests.test_tuning import load_script

SETTINGS = evaluate.Settings(native_scale=100.0, low=1.0, high=1000.0, resamples=200)


def sampled(
    n: int, n_classes: int, true_scale: float, seed: int, spread: float = 0.03
) -> tuple[np.ndarray, np.ndarray]:
    """Scores and labels where ``softmax(true_scale * scores)`` is the true distribution.

    The labels are drawn from those probabilities, so the scores are perfectly calibrated
    at ``true_scale`` and at no other scale.
    """
    rng = np.random.default_rng(seed)
    scores = (0.2 + spread * rng.normal(size=(n, n_classes))).astype(np.float32)
    probs = probabilities(scores, true_scale)
    y = (probs.cumsum(axis=1) < rng.random((n, 1))).sum(axis=1)
    return scores, y.astype(np.int64)


def test_nll_is_the_mean_log_loss_and_survives_extreme_scales() -> None:
    scores = np.array([[0.3, 0.1], [0.2, 0.2]], dtype=np.float32)
    y = np.array([0, 1])
    # Scale 10: logits (3, 1) and (2, 2). By hand: log(1 + e^-2) and log 2.
    expected = (math.log(1 + math.exp(-2.0)) + math.log(2.0)) / 2
    assert temperature.nll(scores, y, 10.0) == pytest.approx(expected, rel=1e-6)
    # The wrong class with a huge margin: the probability underflows, the loss must not.
    assert temperature.nll(scores[:1], np.array([1]), 1e5) == pytest.approx(0.2 * 1e5, rel=1e-5)
    # One scale per image gives each row its own; both rows have unequal scores here, so
    # using the first scale for every row would show.
    uneven = np.array([[0.3, 0.1], [0.25, 0.2]], dtype=np.float32)
    per_image = temperature.log_probabilities(uneven, np.array([10.0, 40.0]))
    assert np.allclose(per_image[0], temperature.log_probabilities(uneven[:1], 10.0)[0])
    assert np.allclose(per_image[1], temperature.log_probabilities(uneven[1:], 40.0)[0])
    assert not np.allclose(per_image[1], temperature.log_probabilities(uneven[1:], 10.0)[0])
    assert np.allclose(np.exp(per_image).sum(axis=1), 1.0)
    for bad in (np.array([10.0, 0.0]), np.array([10.0, np.inf]), np.nan, -1.0):
        with pytest.raises(ValueError, match="positive and finite"):
            temperature.log_probabilities(uneven, bad)
    for bad in (np.array([10.0]), np.array([10.0, 20.0, 30.0]), np.array([[10.0, 20.0]])):
        with pytest.raises(ValueError, match="one scale per image"):
            temperature.log_probabilities(uneven, bad)


def test_slope_of_the_loss_is_its_derivative() -> None:
    scores, y = sampled(500, 4, true_scale=40.0, seed=11)
    for scale in (5.0, 40.0, 150.0):
        h = 1e-4 * scale
        numeric = (
            temperature.nll(scores, y, scale + h) - temperature.nll(scores, y, scale - h)
        ) / (2 * h)
        assert temperature.nll_slope(scores, y, scale) == pytest.approx(numeric, rel=1e-4)
    assert temperature.nll_slope(scores, y, 5.0) < 0 < temperature.nll_slope(scores, y, 150.0)


def test_reported_nll_is_the_fitted_objective_even_where_probabilities_underflow() -> None:
    # Cosine scores 1 and -1 at scale 500: the true class has probability e^-1000, which is
    # zero in floating point. The loss is 1000 nats and must be reported as that.
    scores = np.array([[1.0, -1.0]], dtype=np.float32)
    y = np.array([1])
    summary = temperature.summarise(temperature.log_probabilities(scores, 500.0), y, 15)
    assert summary.nll == pytest.approx(1000.0) == temperature.nll(scores, y, 500.0)


def test_fit_recovers_the_scale_the_labels_were_drawn_with() -> None:
    scores, y = sampled(20_000, 4, true_scale=40.0, seed=0)
    assert temperature.fit_scale(scores, y, low=1.0, high=1000.0) == pytest.approx(40.0, rel=0.05)


def test_scores_inflated_threefold_get_a_third_of_the_scale() -> None:
    # The same labels, with every score multiplied by three: the logits that explain the
    # labels are unchanged, so the fitted scale must drop by exactly that factor. In the
    # usual wording the inflated scores need a temperature three times as high.
    scores, y = sampled(5_000, 4, true_scale=40.0, seed=1)
    plain = temperature.fit_scale(scores, y, low=1.0, high=1000.0)
    inflated = temperature.fit_scale(3 * scores, y, low=1.0, high=1000.0)
    assert plain / inflated == pytest.approx(3.0, rel=1e-4)


def test_fit_is_the_minimum_of_the_loss() -> None:
    scores, y = sampled(2_000, 3, true_scale=25.0, seed=2)
    best = temperature.fit_scale(scores, y, low=1.0, high=1000.0)
    grid = np.exp(np.linspace(math.log(1.0), math.log(1000.0), 4001))
    by_grid = grid[np.argmin([temperature.nll(scores, y, s) for s in grid])]
    assert best == pytest.approx(by_grid, rel=2e-3)
    assert temperature.nll(scores, y, best) <= temperature.nll(scores, y, best * 1.01)
    assert temperature.nll(scores, y, best) <= temperature.nll(scores, y, best / 1.01)


def test_a_loss_without_a_minimum_inside_the_range_is_an_error() -> None:
    # Every label is the top-scoring class: the loss keeps falling as the scale grows.
    scores = np.array([[0.3, 0.1], [0.1, 0.3]] * 10, dtype=np.float32)
    y = np.array([0, 1] * 10)
    with pytest.raises(ValueError, match="no minimum inside the search range"):
        temperature.fit_scale(scores, y, low=1.0, high=1000.0)
    # All classes scored alike: the loss is flat, and "the middle of the range" is no fit.
    with pytest.raises(ValueError, match="slope is 0 at the lower end and 0 at the upper"):
        temperature.fit_scale(np.full((20, 2), 0.2, dtype=np.float32), y, low=1.0, high=1000.0)
    scores, y = sampled(2_000, 3, true_scale=25.0, seed=2)
    with pytest.raises(ValueError, match="no minimum inside the search range"):
        temperature.fit_scale(scores, y, low=50.0, high=1000.0)  # optimum below the range
    with pytest.raises(ValueError, match="no minimum inside the search range"):
        temperature.fit_scale(scores, y, low=1.0, high=10.0)  # optimum above the range
    with pytest.raises(ValueError, match="low < high"):
        temperature.fit_scale(scores, y, low=10.0, high=1.0)
    for tol in (-1.0, 0.0, math.inf, math.nan):
        with pytest.raises(ValueError, match="tol must be positive and finite"):
            temperature.fit_scale(scores, y, low=1.0, high=1000.0, tol=tol)
    with pytest.raises(ValueError, match="no images"):
        temperature.fit_scale(scores[:0], y[:0], low=1.0, high=10.0)


@pytest.mark.parametrize("optimum", [1.00001, 2.0, 37.5, 999.99])
def test_an_optimum_anywhere_strictly_inside_the_range_is_found(optimum: float) -> None:
    # Four identical images with two classes, three labeled with the top class. The loss is
    # lowest where the top class gets probability 3/4, that is at scale * gap = log 3.
    gap = math.log(3.0) / optimum
    scores = np.tile(np.array([[gap, 0.0]]), (4, 1))
    y = np.array([0, 0, 0, 1])
    assert temperature.fit_scale(scores, y, low=1.0, high=1000.0) == pytest.approx(
        optimum, rel=1e-5
    )


def test_a_tolerance_nothing_can_reach_still_ends() -> None:
    scores, y = sampled(200, 3, true_scale=25.0, seed=2)
    reference = temperature.fit_scale(scores, y, low=1.0, high=1000.0)
    assert temperature.fit_scale(scores, y, low=1.0, high=1000.0, tol=1e-20) == pytest.approx(
        reference, rel=1e-5
    )


def test_ece_by_hand() -> None:
    # Two bins of width 0.5 with gaps of different size and opposite sign.
    # Lower bin: confidences 0.2 and 0.4, both correct: accuracy 1.0 against 0.3, gap +0.7.
    # Upper bin: 0.6, 0.8, 0.9, 0.9, two correct: accuracy 0.5 against 0.8, gap -0.3.
    confidence = np.array([0.2, 0.4, 0.6, 0.8, 0.9, 0.9])
    correct = np.array([True, True, True, False, True, False])
    assert temperature.ece(confidence, correct, 2) == pytest.approx((2 * 0.7 + 4 * 0.3) / 6)
    bins = temperature.reliability(confidence, correct, 2)
    assert [(b.low, b.high, b.count) for b in bins] == [(0.0, 0.5, 2), (0.5, 1.0, 4)]
    assert bins[0].mean_confidence == pytest.approx(0.3) and bins[0].accuracy == 1.0
    assert bins[1].mean_confidence == pytest.approx(0.8) and bins[1].accuracy == 0.5
    # One bin compares the two overall means only: the opposite gaps cancel almost fully.
    assert temperature.ece(confidence, correct, 1) == pytest.approx(abs(4 / 6 - 3.8 / 6))


def test_ece_agrees_with_the_reliability_table_and_handles_empty_bins() -> None:
    rng = np.random.default_rng(0)
    confidence = rng.uniform(0.4, 1.0, size=500)
    correct = rng.random(500) < confidence
    bins = temperature.reliability(confidence, correct, 15)
    assert sum(b.count for b in bins) == 500
    assert bins[0].count == 0 and math.isnan(bins[0].accuracy)
    by_table = sum(b.count * abs(b.accuracy - b.mean_confidence) for b in bins if b.count) / 500
    assert temperature.ece(confidence, correct, 15) == pytest.approx(by_table)


def test_bin_edges_belong_to_the_lower_bin_and_zero_to_the_first() -> None:
    bins = temperature.reliability(np.array([0.0, 0.5, 1.0]), np.array([True, True, True]), 2)
    assert [b.count for b in bins] == [2, 1]


@pytest.mark.parametrize("n_bins", [3, 7, 10, 15])
def test_an_image_lies_inside_the_edges_its_bin_reports(n_bins: int) -> None:
    # k / n_bins is not always the floating-point number a bin is cut at (5 / 7 is not).
    # Whatever range a bin reports has to hold the images counted in it.
    for k in range(n_bins + 1):
        value = k / n_bins
        bins = temperature.reliability(np.array([value]), np.array([True]), n_bins)
        (holder,) = [b for b in bins if b.count]
        assert holder.low < value <= holder.high or (value == 0.0 and holder.low == 0.0)


def test_equal_mass_ece_by_hand() -> None:
    # Cut into two halves of three by confidence, with gaps of opposite sign: the lower half
    # is all correct (too modest), the upper half one in three (too sure). Pooling the six
    # images would compare 4/6 with 3.8/6 and report almost nothing.
    confidence = np.array([0.9, 0.2, 0.6, 0.4, 0.9, 0.8])
    correct = np.array([False, True, True, True, False, True])
    lower = abs(1.0 - (0.2 + 0.4 + 0.6) / 3)
    upper = abs(1 / 3 - (0.8 + 0.9 + 0.9) / 3)
    assert temperature.ece_equal_mass(confidence, correct, 2) == pytest.approx((lower + upper) / 2)
    assert temperature.ece_equal_mass(confidence, correct, 1) == pytest.approx(abs(4 - 3.8) / 6)


def test_equal_mass_bins_are_cut_between_distinct_confidences() -> None:
    # Three labels at 0.5 (all right) and four at 0.875 (two right). The median is 0.875
    # itself; a cut "at the median" would put all seven into one bin and report zero. The
    # cut belongs between the two values: 3 * |1 - 0.5| + 4 * |0.5 - 0.875| over 7.
    confidence = np.array([0.5] * 3 + [0.875] * 4)
    correct = np.array([True, True, True, True, True, False, False])
    assert temperature.ece_equal_mass(confidence, correct, 2) == pytest.approx(3 / 7)
    # More bins than distinct values: still the two groups.
    assert temperature.ece_equal_mass(confidence, correct, 15) == pytest.approx(3 / 7)
    assert temperature.ece_equal_mass(np.full(4, 0.5), np.array([True, True, False, False]), 3) == 0


def test_equal_mass_ece_does_not_depend_on_the_order_of_tied_images() -> None:
    # Four labels at confidence 0.5, two of them right: calibrated, in whatever order.
    confidence = np.full(4, 0.5)
    for correct in ([True, True, False, False], [True, False, True, False]):
        assert temperature.ece_equal_mass(confidence, np.array(correct), 2) == 0.0
    rng = np.random.default_rng(0)
    confidence = np.round(rng.uniform(0.3, 1.0, size=300), 1)  # many ties
    correct = rng.random(300) < confidence
    shuffled = rng.permutation(300)
    assert temperature.ece_equal_mass(confidence, correct, 5) == pytest.approx(
        temperature.ece_equal_mass(confidence[shuffled], correct[shuffled], 5)
    )


def test_calibration_inputs_are_checked() -> None:
    ok = np.array([0.5, 0.6])
    with pytest.raises(ValueError, match="at least one bin"):
        temperature.ece(ok, np.array([True, False]), 0)
    with pytest.raises(ValueError, match="equal length"):
        temperature.ece(ok, np.array([True]), 5)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        temperature.ece(np.array([0.5, 1.2]), np.array([True, False]), 5)
    with pytest.raises(ValueError, match="level"):
        temperature.percentile_interval(np.array([1.0, 2.0]), 1.0)


def test_brier_by_hand() -> None:
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.1, 0.8]])
    y = np.array([0, 1])
    first = 0.3**2 + 0.2**2 + 0.1**2
    second = 0.1**2 + 0.9**2 + 0.8**2
    assert temperature.brier(probs, y) == pytest.approx((first + second) / 2)


def test_summary_of_calibrated_scores_has_a_small_error() -> None:
    scores, y = sampled(50_000, 4, true_scale=40.0, seed=3)
    at_truth = temperature.summarise(temperature.log_probabilities(scores, 40.0), y, 15)
    too_sure = temperature.summarise(temperature.log_probabilities(scores, 120.0), y, 15)
    assert at_truth.ece < 0.01 and at_truth.ece_equal_mass < 0.01
    assert abs(at_truth.mean_confidence - at_truth.accuracy) < 0.01
    assert too_sure.ece > 0.1 and too_sure.mean_confidence > too_sure.accuracy + 0.1
    assert too_sure.accuracy == at_truth.accuracy  # the labels are the same ones
    assert too_sure.nll > at_truth.nll and too_sure.brier > at_truth.brier
    assert at_truth.nll == pytest.approx(temperature.nll(scores, y, 40.0))


def test_cross_fitting_scores_every_image_with_a_scale_fitted_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scores, y = sampled(600, 3, true_scale=30.0, seed=4)
    fold_of = np.arange(600) % 3
    fitted_on: list[np.ndarray] = []
    real = temperature.fit_scale

    def spy(s: np.ndarray, labels: np.ndarray, **kwargs: float) -> float:
        fitted_on.append(s)
        return real(s, labels, **kwargs)

    monkeypatch.setattr(temperature, "fit_scale", spy)
    scale_of, scales = temperature.cross_fitted(scores, y, fold_of, low=1.0, high=1000.0)
    assert len(scales) == 3 and len(set(scales)) == 3
    for fold, (used, scale) in enumerate(zip(fitted_on, scales, strict=True)):
        assert np.array_equal(used, scores[fold_of != fold])  # the fold itself is left out
        assert (scale_of[fold_of == fold] == scale).all()
    with pytest.raises(ValueError, match="two folds"):
        temperature.cross_fitted(scores, y, np.zeros(600, dtype=int), low=1.0, high=1000.0)


def test_folds_spread_every_class_evenly_and_follow_the_seed() -> None:
    y = np.array([0] * 50 + [1] * 10 + [2] * 5)
    folds = evaluate.stratified_folds(y, 5, seed=0)
    for c, per_fold in ((0, 10), (1, 2), (2, 1)):
        assert np.bincount(folds[y == c], minlength=5).tolist() == [per_fold] * 5
    assert np.array_equal(folds, evaluate.stratified_folds(y, 5, seed=0))
    assert not np.array_equal(folds, evaluate.stratified_folds(y, 5, seed=1))
    with pytest.raises(ValueError, match="fewer than 6"):
        evaluate.stratified_folds(y, 6, seed=0)


def test_calibrate_undoes_an_overconfident_scale_without_touching_the_labels() -> None:
    # Truth at scale 40; the "encoder" claims 100, which is far too sure.
    scores, y = sampled(6_000, 4, true_scale=40.0, seed=5)
    other_scores, other_y = sampled(9_000, 4, true_scale=40.0, seed=6)
    classes = ["a", "b", "c", "d"]
    result = evaluate.calibrate(scores, y, classes, SETTINGS, held_out=(other_scores, other_y))
    assert result.scale == pytest.approx(40.0, rel=0.08)
    fit, held = result.fit, result.held_out
    assert held is not None and (fit.n, held.n) == (6_000, 9_000)
    assert list(fit.variants) == ["native", "in_sample", "cross_fitted"]
    assert list(held.variants) == ["native", "fitted"]
    native, in_sample, crossed = fit.variants.values()
    assert native.scales == (100.0,) and in_sample.scales == (result.scale,)
    # The recorded scales are the five fits in fold order, as they were made.
    fold_of = evaluate.stratified_folds(y, SETTINGS.folds, SETTINGS.seed)
    assert crossed.scales == tuple(
        temperature.fit_scale(scores[fold_of != fold], y[fold_of != fold], low=1.0, high=1000.0)
        for fold in range(5)
    )
    assert list(crossed.scales) != sorted(crossed.scales)
    # The reported loss is the objective that was minimised, at the scale that minimised it.
    assert in_sample.summary.nll == temperature.nll(scores, y, result.scale)
    assert in_sample.summary.nll < min(native.summary.nll, crossed.summary.nll)
    # Which label an image gets is the same under every scale, so accuracy is too.
    assert native.summary.accuracy == in_sample.summary.accuracy == crossed.summary.accuracy
    assert native.summary.accuracy == float((predict(scores) == y).mean())
    assert native.summary.ece > 0.15 and crossed.summary.ece < 0.03
    assert held.variants["native"].summary.ece > 0.15
    assert held.variants["fitted"].summary.ece < 0.03
    # The change is measured against the first variant on the same resamples.
    assert native.ece_change is None
    assert crossed.ece_change is not None
    change, low, high = crossed.ece_change
    assert change == crossed.summary.ece - native.summary.ece
    assert low < change < high < 0
    low, high = native.ece_interval
    assert low < native.summary.ece < high
    assert sum(b.count for b in crossed.bins) == 6_000 and len(crossed.bins) == 15


def test_changes_are_paired_on_the_same_resamples() -> None:
    scores, y = sampled(400, 3, true_scale=30.0, seed=10)
    result = evaluate.measure(
        scores, y, ["a", "b", "c"], {"first": 60.0, "same": 60.0, "other": 30.0}, SETTINGS
    )
    # Two candidates with the same scale see the same images in every resample, so their
    # difference is exactly zero each time. Independent resamples would give a wide interval.
    assert result.variants["same"].ece_change == (0.0, 0.0, 0.0)
    assert result.variants["other"].scales == (30.0,)
    assert result.variants["same"].ece_interval == result.variants["first"].ece_interval
    change, low, high = result.variants["other"].ece_change or (0, 0, 0)
    assert low < change < high and (low, high) != (0.0, 0.0)


def test_predicted_class_table_counts_and_scores_each_label() -> None:
    scores = np.array([[0.3, 0.1, 0.1], [0.3, 0.2, 0.1], [0.1, 0.3, 0.1]] * 5, dtype=np.float32)
    y = np.array([0, 1, 1] * 5)
    settings = evaluate.Settings(native_scale=10.0, low=1.0, high=1000.0, resamples=5)
    probs = probabilities(scores, 10.0)
    result = evaluate.measure(scores, y, ["x", "y", "z"], {"native": 10.0}, settings)
    x, second, never = result.variants["native"].by_predicted
    assert (x.name, x.count, x.precision) == ("x", 10, 0.5)
    assert x.mean_confidence == pytest.approx((probs[0, 0] + probs[1, 0]) / 2)
    assert (second.count, second.precision) == (5, 1.0)
    assert never.count == 0 and math.isnan(never.precision) and math.isnan(never.mean_confidence)


def test_a_rescaling_that_changes_a_label_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    scores, y = sampled(50, 3, true_scale=30.0, seed=7)
    settings = evaluate.Settings(native_scale=10.0, low=1.0, high=1000.0, resamples=5)
    with pytest.raises(ValueError, match="positive"):
        evaluate.measure(scores, y, ["a", "b", "c"], {"native": -10.0}, settings)
    # One scale per image: identical fits stay five recorded fits, and the record is required.
    per_image = {"native": np.full(50, 10.0)}
    with pytest.raises(ValueError, match="which scales were fitted"):
        evaluate.measure(scores, y, ["a", "b", "c"], per_image, settings)
    repeated = evaluate.measure(
        scores, y, ["a", "b", "c"], per_image, settings, fitted_scales={"native": [10.0] * 5}
    )
    assert repeated.variants["native"].scales == (10.0,) * 5
    # Whatever produces the probabilities, labels that differ from the raw scores' stop the run.
    real = temperature.log_probabilities
    monkeypatch.setattr(temperature, "log_probabilities", lambda s, scale: real(-s, scale))
    with pytest.raises(RuntimeError, match="change which class is predicted"):
        evaluate.measure(scores, y, ["a", "b", "c"], {"native": 10.0}, settings)


def test_settings_reject_values_that_make_no_experiment() -> None:
    with pytest.raises(ValueError, match="native_scale"):
        evaluate.Settings(native_scale=100.0, low=1.0, high=50.0)
    with pytest.raises(ValueError, match="two bins"):
        evaluate.Settings(native_scale=100.0, low=1.0, high=1000.0, folds=1)
    with pytest.raises(ValueError, match="level"):
        evaluate.Settings(native_scale=100.0, low=1.0, high=1000.0, level=95)


def test_figure_is_written_and_refuses_what_it_cannot_draw(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    confidence = rng.uniform(0.3, 1.0, size=400)
    bins = temperature.reliability(confidence, rng.random(400) < confidence, 15)
    path = tmp_path / "deep" / "figure.png"
    figure.reliability_figure({"one": {"a": bins, "b": bins}, "two": {"a": bins}}, path, title="t")
    first = path.read_bytes()
    assert first.startswith(b"\x89PNG")
    figure.reliability_figure({"one": {"a": bins, "b": bins}, "two": {"a": bins}}, path, title="t")
    assert path.read_bytes() == first
    with pytest.raises(ValueError, match="one to 2 series"):
        figure.reliability_figure({"one": {"a": bins, "b": bins, "c": bins}}, path, title="t")
    with pytest.raises(ValueError, match="at least one panel"):
        figure.reliability_figure({}, path, title="t")


def test_report_names_every_variant_and_keeps_the_roles_apart() -> None:
    scores, y = sampled(3_000, 3, true_scale=40.0, seed=8)
    other = sampled(4_000, 3, true_scale=40.0, seed=9)
    classes = ["a", "b", "c"]
    with_check = {"weather": evaluate.calibrate(scores, y, classes, SETTINGS, held_out=other)}
    text = report.render(
        with_check,
        SETTINGS,
        model_id="model",
        prompt_version="v9",
        fit_role="dev",
        check_role="probe_train",
        figure="figures/c.png",
        notes=["A note from the config."],
    )
    result = with_check["weather"]
    assert f"| weather | 3,000 | 100 | {result.scale:.2f} |" in text
    assert f"{100 / result.scale:.3f}" in text
    for name in report.NAMES.values():
        assert name in text
    assert "| probe_train | 4,000 | fitted on the other role |" in text
    assert "](figures/c.png)" in text and "- A note from the config." in text
    assert "images of the `probe_train` role by the label they were given" in text
    crossed = result.fit.variants["cross_fitted"]
    change, low, high = crossed.ece_change or (0, 0, 0)
    assert f"{100 * change:+.2f} ({100 * low:+.2f} to {100 * high:+.2f})" in text
    record = report.summarise(with_check, SETTINGS, model_id="model", prompt_version="v9")
    # The record names the scores the scales were fitted for; the triage step checks them.
    assert (record["encoder"], record["prompts"]) == ("model", "v9")
    assert record["weather"]["scale"] == result.scale  # type: ignore[index]
    assert record["weather"]["held_out"]["fitted"]["scales"] == [result.scale]  # type: ignore[index]
    assert record["weather"]["fit"]["native"]["ece_change"] is None  # type: ignore[index]

    alone = {"weather": evaluate.calibrate(scores, y, classes, SETTINGS)}
    text = report.render(
        alone, SETTINGS, model_id="model", prompt_version="v9", fit_role="dev", check_role=None
    )
    assert "probe_train" not in text and "![" not in text
    assert "images of the `dev` role by the label they were given" in text
    record = report.summarise(alone, SETTINGS, model_id="model", prompt_version="v9")
    assert "held_out" not in record["weather"]  # type: ignore[operator]


class CalibrationRun:
    """A dev role and a training pool on disk, and the script's command line for them.

    Every fourth image carries the label of another class than the one it shows, so that
    the zero-shot labels are right three times in four and a finite scale fits best.
    """

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.spec = ModelSpec(name="Model-A", pretrained="tag", resize_mode="squash")
        self.root = tmp_path
        names = [scoreable_classes(t) for t in LABEL_TYPES]
        self.shown: dict[str, dict[str, tuple[str, ...]]] = {}
        self.rows: dict[str, dict[str, tuple[str, ...]]] = {}
        for role, n in (("dev", 144), ("probe_train", 216)):
            self.shown[role] = {
                f"{role}-{i:03d}": tuple(c[i % len(c)] for c in names) for i in range(n)
            }
            self.rows[role] = {
                image: tuple(c[(i + (i % 4 == 0)) % len(c)] for c in names)
                for i, image in enumerate(self.shown[role])
            }
            self.write_store(role, self.spec)
        text_path(tmp_path, self.spec)
        self.reads: list[tuple[str, str, dict[str, object]]] = []
        monkeypatch.setattr(splits, "load_labels", self.load_labels)
        (tmp_path / "embed.yaml").write_text(yaml.safe_dump({"selected": self.spec.model_dump()}))
        (tmp_path / "labeling.yaml").write_text(yaml.safe_dump({"frozen_prompts": "v0"}))
        (tmp_path / "calibration.yaml").write_text(
            yaml.safe_dump(
                {
                    "native_scale": {"encoder": self.spec.text_model_id, "value": 100.0},
                    "search": {"low": 0.01, "high": 1000.0},
                    "bins": 15,
                    "folds": 3,
                    "seed": 0,
                    "bootstrap": {"resamples": 20, "level": 0.9},
                    "notes": ["How the settings came about."],
                }
            )
        )
        self.out = tmp_path / "out"
        self.command = [
            *("--encoder", str(tmp_path / "embed.yaml")),
            *("--labeling", str(tmp_path / "labeling.yaml")),
            *("--config", str(tmp_path / "calibration.yaml")),
            *("--embeddings-root", str(tmp_path / "embeddings")),
            *("--text-root", str(tmp_path / "text")),
            *("--report", str(self.out / "calibration.md")),
            *("--metrics", str(self.out / "calibration.json")),
            *("--figure", str(self.out / "figures" / "calibration.png")),
        ]
        self.script = load_script("calibrate")

    def write_store(self, role: str, stored_as: ModelSpec) -> None:
        ids = sorted(self.shown[role])
        store_dir = self.root / "embeddings" / self.spec.slug / role
        store.init_store(store_dir, store.store_meta(stored_as.model_id, DIM, ids, 500))
        vectors = np.stack([image_for(*self.shown[role][i]) for i in ids])
        store.write_shard(store_dir, 0, ids, vectors)
        store.finalize(store_dir)

    def load_labels(self, kind: str, role: str, **kwargs: object) -> pa.Table:
        self.reads.append((kind, role, kwargs))
        ids = sorted(self.rows[role])
        columns = {t: [self.rows[role][i][k] for i in ids] for k, t in enumerate(LABEL_TYPES)}
        return pa.table({"image_id": ids} | columns)


def test_calibration_script_reads_dev_and_training_labels_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = CalibrationRun(tmp_path, monkeypatch)
    run.script.main(run.command)
    # No test labels, and nothing that would unlock them.
    assert run.reads == [("image_labels", "dev", {}), ("image_labels", "probe_train", {})]
    record = json.loads((run.out / "calibration.json").read_text())
    assert record["settings"]["folds"] == 3 and record["settings"]["level"] == 0.9
    assert (record["encoder"], record["prompts"]) == (run.spec.model_id, "v0")
    for label_type in LABEL_TYPES:
        entry = record[label_type]
        assert (entry["fit"]["n"], entry["held_out"]["n"]) == (144, 216)
        assert entry["fit"]["native"]["accuracy"] == 0.75
        assert entry["held_out"]["fitted"]["accuracy"] == 0.75
        assert entry["held_out"]["fitted"]["scales"] == [entry["scale"]]
        # Three in four right among equally scored wrong classes: the best scale makes the
        # confidence 0.75, far below what the encoder's scale of 100 claims.
        assert entry["fit"]["in_sample"]["mean_confidence"] == pytest.approx(0.75, abs=1e-4)
        assert entry["fit"]["in_sample"]["ece"] < 1e-4 < entry["fit"]["native"]["ece"]
    text = (run.out / "calibration.md").read_text()
    assert "](figures/calibration.png)" in text and "- How the settings came about." in text
    first = {p.name: p.read_bytes() for p in sorted(run.out.rglob("*")) if p.is_file()}
    assert sorted(first) == ["calibration.json", "calibration.md", "calibration.png"]
    run.script.main(run.command)
    assert {p.name: p.read_bytes() for p in sorted(run.out.rglob("*")) if p.is_file()} == first


def test_calibration_script_refuses_a_store_of_another_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = CalibrationRun(tmp_path, monkeypatch)
    shutil.rmtree(tmp_path / "embeddings" / run.spec.slug / "dev")
    run.write_store("dev", run.spec.model_copy(update={"resize_mode": "longest"}))
    with pytest.raises(store.StoreMismatchError):
        run.script.main(run.command)
    assert not run.out.exists()


def test_calibration_script_refuses_the_native_scale_of_another_encoder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = CalibrationRun(tmp_path, monkeypatch)
    config = tmp_path / "calibration.yaml"
    raw = yaml.safe_load(config.read_text())
    raw["native_scale"]["encoder"] = "open_clip:Model-B/tag"
    config.write_text(yaml.safe_dump(raw))
    with pytest.raises(SystemExit, match="native scale of open_clip:Model-B/tag"):
        run.script.main(run.command)
    assert run.reads == [] and not run.out.exists()
