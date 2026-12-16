import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn import metrics as sk

from dsm.eval import metrics

CLASSES = ["clear", "rainy", "foggy"]


def test_hand_computed_example() -> None:
    # true:  clear clear clear clear rainy rainy foggy
    # pred:  clear clear rainy clear rainy clear clear
    y_true = metrics.encode(["clear"] * 4 + ["rainy"] * 2 + ["foggy"], CLASSES)
    y_pred = metrics.encode(
        ["clear", "clear", "rainy", "clear", "rainy", "clear", "clear"], CLASSES
    )
    matrix = metrics.confusion_matrix(y_true, y_pred, 3)
    assert matrix.tolist() == [[3, 1, 0], [1, 1, 0], [1, 0, 0]]
    scores = metrics.class_scores(matrix)
    # clear: 3 of 5 predictions right, 3 of 4 true ones found
    assert scores.precision.tolist() == pytest.approx([3 / 5, 1 / 2, 0.0])
    assert scores.recall.tolist() == pytest.approx([3 / 4, 1 / 2, 0.0])
    assert scores.f1.tolist() == pytest.approx([2 / 3, 1 / 2, 0.0])
    assert scores.support.tolist() == [4, 2, 1]
    assert metrics.accuracy(matrix) == pytest.approx(4 / 7)
    assert metrics.macro_f1(matrix) == pytest.approx((2 / 3 + 1 / 2 + 0) / 3)
    assert metrics.balanced_accuracy(matrix) == pytest.approx((3 / 4 + 1 / 2 + 0) / 3)


def test_class_absent_from_ground_truth_is_left_out_of_macro_averages() -> None:
    y_true = metrics.encode(["clear", "clear", "rainy"], CLASSES)
    y_pred = metrics.encode(["clear", "foggy", "rainy"], CLASSES)  # foggy predicted, never true
    matrix = metrics.confusion_matrix(y_true, y_pred, 3)
    scores = metrics.class_scores(matrix)
    assert scores.f1[2] == 0.0 and scores.support[2] == 0
    assert metrics.macro_f1(matrix) == pytest.approx((2 / 3 + 1.0) / 2)
    assert metrics.balanced_accuracy(matrix) == pytest.approx((1 / 2 + 1.0) / 2)


def test_encode_rejects_unknown_and_duplicate_names() -> None:
    with pytest.raises(ValueError, match="outside the class list"):
        metrics.encode(["hail"], CLASSES)
    with pytest.raises(ValueError, match="duplicate"):
        metrics.encode(["clear"], ["clear", "clear"])


def test_majority_baseline_takes_the_class_from_the_reference_labels() -> None:
    reference = metrics.encode(["clear"] * 5 + ["rainy"] * 2, CLASSES)
    y_true = metrics.encode(["rainy"] * 3 + ["clear"], CLASSES)  # majority here is rainy
    majority, score = metrics.majority_baseline(y_true, reference, 3)
    assert CLASSES[majority] == "clear"
    assert score == pytest.approx(1 / 4)


@settings(max_examples=60, deadline=None)
@given(st.lists(st.tuples(st.integers(0, 3), st.integers(0, 3)), min_size=1, max_size=200))
def test_agrees_with_scikit_learn(pairs: list[tuple[int, int]]) -> None:
    y_true = np.array([t for t, _ in pairs])
    y_pred = np.array([p for _, p in pairs])
    labels = [0, 1, 2, 3]
    matrix = metrics.confusion_matrix(y_true, y_pred, 4)
    assert matrix.tolist() == sk.confusion_matrix(y_true, y_pred, labels=labels).tolist()
    p, r, f, s = sk.precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    ours = metrics.class_scores(matrix)
    np.testing.assert_allclose(ours.precision, p)
    np.testing.assert_allclose(ours.recall, r)
    np.testing.assert_allclose(ours.f1, f)
    assert ours.support.tolist() == s.tolist()
    assert metrics.accuracy(matrix) == pytest.approx(sk.accuracy_score(y_true, y_pred))
    present = sorted(set(y_true.tolist()))
    assert metrics.macro_f1(matrix) == pytest.approx(
        sk.f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    )
    assert metrics.balanced_accuracy(matrix) == pytest.approx(
        sk.recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    )


def test_bootstrap_interval_brackets_the_estimate_and_narrows_with_more_data() -> None:
    rng = np.random.default_rng(1)

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        y_true = rng.integers(0, 3, size=n)
        wrong = rng.random(n) < 0.3  # about 70% accuracy
        y_pred = np.where(wrong, (y_true + 1) % 3, y_true)
        return y_true, y_pred

    widths = []
    for n in (200, 5000):
        y_true, y_pred = sample(n)
        point = metrics.accuracy(metrics.confusion_matrix(y_true, y_pred, 3))
        low, high = metrics.bootstrap_ci(y_true, y_pred, 3, metrics.accuracy, n_resamples=500)
        assert low <= point <= high
        widths.append(high - low)
    assert widths[1] < widths[0] / 3  # 25 times the data: about a fifth of the width
    # For a proportion the interval should be close to the textbook 1.96 * sqrt(p(1-p)/n).
    assert widths[1] == pytest.approx(2 * 1.96 * np.sqrt(0.7 * 0.3 / 5000), rel=0.15)


def test_bootstrap_is_reproducible_and_validates_input() -> None:
    y = np.array([0, 1, 1, 0, 2, 2, 1])
    a = metrics.bootstrap_ci(y, y[::-1].copy(), 3, metrics.macro_f1, seed=3, n_resamples=200)
    b = metrics.bootstrap_ci(y, y[::-1].copy(), 3, metrics.macro_f1, seed=3, n_resamples=200)
    assert a == b
    with pytest.raises(ValueError, match="empty"):
        metrics.bootstrap_ci(np.array([], int), np.array([], int), 3, metrics.accuracy)
    with pytest.raises(ValueError, match="confidence"):
        metrics.bootstrap_ci(y, y, 3, metrics.accuracy, confidence=1.5)
    with pytest.raises(ValueError, match="differ in length"):
        metrics.confusion_matrix(y, y[:3], 3)
