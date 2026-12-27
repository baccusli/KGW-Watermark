import pytest
import math

from detector import detect_watermark

def test_detect_watermark_empty_token_list():
    tokens = []

    vocabulary = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    secret_key = "monkey"
    gamma = 0.5

    with pytest.raises(ValueError):
        detect_watermark(tokens, vocabulary, secret_key, gamma)

def test_detect_watermark_invalid_gamma():
    tokens = ["cat", "dog", "bird"]

    vocabulary = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    secret_key = "monkey"
    gamma = 3.4

    with pytest.raises(ValueError):
        detect_watermark(tokens, vocabulary, secret_key, gamma)

def test_detect_watermark_finite_z_score():
    tokens = ["cat", "dog", "bird"]

    vocabulary = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    secret_key = "monkey"
    gamma = 0.6

    G, T, gt, z_score = detect_watermark(tokens, vocabulary, secret_key, gamma)

    assert math.isfinite(z_score)

def test_detect_watermak_reproduciblity():
    tokens = ["cat", "dog", "bird"]

    vocabulary = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    secret_key = "monkey"
    gamma = 0.6

    restult = detect_watermark(tokens, vocabulary, secret_key, gamma)

    assert restult == detect_watermark(tokens, vocabulary, secret_key, gamma)