import math
from language_model import softmax


def test_softmax():
    probabilities = softmax([2.0, 1.5, 1.0])
    assert all(0 <= p <= 1 for p in probabilities)
    assert math.isclose(sum(probabilities), 1.0)


def test_equal_logits():
    probabilities = softmax([2.0, 2.0, 2.0])
    assert all(math.isclose(p, 1 / 3) for p in probabilities)


def test_large_logits():
    probabilities = softmax([1000, 1001, 1002])
    assert all(math.isfinite(p) for p in probabilities)
    assert math.isclose(sum(probabilities), 1.0)
