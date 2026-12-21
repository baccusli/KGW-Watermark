import pytest

from language_model import BigramLanguageModel

def test_get_logits():
    transitions = {
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    model = BigramLanguageModel(transitions)
    logits = model.get_logits("cat")

    assert logits == transitions["cat"]

def test_get_logits_invalid_token():
    transitions = {
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    model = BigramLanguageModel(transitions)

    with pytest.raises(ValueError):
        logits = model.get_logits("monkey")

def test_get_logits_returns_copy():
    transitions = {
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    model = BigramLanguageModel(transitions)
    logits = model.get_logits("cat")
    logits[0] = 42

    assert logits != model.get_logits("cat")