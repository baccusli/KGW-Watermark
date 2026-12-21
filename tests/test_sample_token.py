import pytest

from language_model import sample_token
import random

def test_sample_token_single_token():
    vocabulary = ["monkey"]
    probabilities = [1.0]
    rng = random.Random(42)

    token = sample_token(vocabulary, probabilities, rng)

    assert vocabulary[0] == token

def test_sample_token_probability_one():
    vocabulary = ["cat", "dog", "fish"]
    probabilities = [0.0, 1.0, 0.0]
    rng = random.Random(42)

    token = sample_token(vocabulary, probabilities, rng)

    assert "dog" == token

def test_sample_token_reproducibility():
    vocabulary = ["cat", "dog", "fish"]
    probabilities = [0.3, 0.3, 0.4]

    rng1 = random.Random(42)
    rng2 = random.Random(42)

    token1 = sample_token(vocabulary, probabilities, rng1)
    token2 = sample_token(vocabulary, probabilities, rng2)

    assert token1 == token2

def test_sample_token_different_lengths():
    with pytest.raises(ValueError):
        sample_token(["cat", "dog"], [1.0])

def test_sample_token_negative_probability():
    with pytest.raises(ValueError):
        sample_token(["cat", "dog"], [1.5, -0.5])

def test_sample_token_invalid_sum():
    with pytest.raises(ValueError):
        sample_token(["cat", "dog"], [0.3, 0.3])

def test_sample_token_empty_vocabulary():
    with pytest.raises(ValueError):
        sample_token([], [])

def test_sample_token_empty_probabilities():
    with pytest.raises(ValueError):
        sample_token(["cat", "dog"], [])

def test_sample_token_non_finite_probability():
    with pytest.raises(ValueError):
        sample_token(["cat", "dog"], [float("nan"), 1.0])