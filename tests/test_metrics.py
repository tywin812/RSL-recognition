import numpy as np

from rsl.evaluation.ensemble import blend, fit_weight
from rsl.evaluation.metrics import (
    classification_metrics,
    confusion_matrix,
    macro_f1,
    most_confused_pairs,
    topk_accuracy,
)
from rsl.evaluation.predictions import Predictions


def test_topk_and_f1():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6], [0.5, 0.4, 0.1]])
    labels = np.array([0, 1, 1])
    assert np.isclose(topk_accuracy(probs, labels, 1), 1 / 3)
    assert np.isclose(topk_accuracy(probs, labels, 2), 1.0)
    cm = confusion_matrix(probs.argmax(1), labels, 3)
    assert 0 <= macro_f1(cm) <= 1
    m = classification_metrics(probs, labels)
    assert set(m) == {"top1", "top5", "macro_f1", "num_samples"}
    assert len(most_confused_pairs(probs, labels, ["a", "b", "c"])) > 0


def test_fit_weight_prefers_better_model():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 10, 500)
    good = np.eye(10)[labels] * 0.6 + rng.random((500, 10)) * 0.4
    bad = rng.random((500, 10))
    w, curve = fit_weight(good, bad, labels, 0.1)
    assert w >= 0.5 and len(curve) == 11
    assert np.allclose(blend(good, bad, 1.0), good)


def test_predictions_alignment(tmp_path):
    a = Predictions(np.array(["x", "y"]), np.array([0, 1]), np.eye(2), ["a", "b"])
    b = Predictions(np.array(["y", "x"]), np.array([1, 0]), np.eye(2)[::-1], ["a", "b"])
    a.save(tmp_path / "a.npz")
    loaded = Predictions.load(tmp_path / "a.npz")
    assert (b.aligned_to(loaded).ids == loaded.ids).all()
    assert np.allclose(b.aligned_to(loaded).probs, loaded.probs)
