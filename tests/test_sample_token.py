from language_model import sample_token
import random

def test_sample_token_single_token():
    vocabulary = ["monkey"]
    probabilities = [1.0]
    rng = random.Random(42)

    token = sample_token(vocabulary, probabilities, rng)

    assert vocabulary[0] == token
