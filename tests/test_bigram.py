import pytest

from language_model import BigramLanguageModel

def test_bigram_invalid_transition_length():
    transitions = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    with pytest.raises(ValueError):
        model = BigramLanguageModel(transitions)

def test_bigram_valid_transitions():
    transitions = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    model = BigramLanguageModel(transitions)

    assert model.transitions == transitions
    assert model.vocabulary == list(transitions.keys())