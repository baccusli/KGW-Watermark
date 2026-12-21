import pytest

from language_model import BigramLanguageModel

def test_bigram_invalid_transition_length():
    transitions = {
        "cat": [0.1, 2.0],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    with pytest.raises(ValueError):
        model = BigramLanguageModel(transitions)