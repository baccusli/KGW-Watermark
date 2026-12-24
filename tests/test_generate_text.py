import pytest
import random

from generation import generate_text
from language_model import BigramLanguageModel

def test_generate_text_num_tokens():
    transitions = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    model = BigramLanguageModel(transitions)
    num_tokens = 5
    text = generate_text(model, num_tokens)

    assert len(text) == num_tokens

def test_generate_text_accepts_bos():
    transitions = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    model = BigramLanguageModel(transitions)
    num_tokens = 1
    text = generate_text(model, num_tokens)

    assert text[0] != "<BOS>" and text[0] in model.vocabulary

def test_generate_text_invalid_num_tokens():
    transitions = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    model = BigramLanguageModel(transitions)
    num_tokens = 0
    with pytest.raises(ValueError):
        text = generate_text(model, num_tokens)

def test_generate_text_missing_watermark_parameters():
    transitions = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    model = BigramLanguageModel(transitions)
    num_tokens = 42
    with pytest.raises(ValueError):
        text = generate_text(model, num_tokens, watermark = True)

def test_generate_text_without_watermark():
    transitions = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }
    
    model = BigramLanguageModel(transitions)
    num_tokens = 10
    rng = random.Random(42)
    
    tokens = generate_text(model, num_tokens, rng = rng)
    
    assert len(tokens) == num_tokens
    assert all(token in model.vocabulary for token in tokens)

def test_generate_text_with_watermark():
    transitions = {
        "<BOS>": [3.4, 0.2, 0.4],
        "cat": [0.1, 2.0, 0.5],
        "dog": [1.5, 0.2, 0.8],
        "bird": [0.3, 0.7, 1.8]
    }

    model = BigramLanguageModel(transitions)
    num_tokens = 10
    rng = random.Random(42)

    tokens = generate_text(model, num_tokens, watermark = True, secret_key = "monkey", gamma = 0.5, delta = 2.0, rng = rng)

    assert len(tokens) == num_tokens
    assert all(token in model.vocabulary for token in tokens)