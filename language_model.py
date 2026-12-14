import math
import random

def softmax(logits):
    maximum = max(logits)
    exps = [math.exp(logit - maximum) for logit in logits]
    total = sum(exps)
    return [exp / total for exp in exps]

def sample_token(vocabulary, probabilities, rng=None):
    if rng is None:
        rng = random.Random()

    if len(vocabulary) != len(probabilities):
        raise ValueError("Vocabulary and probabilities must have the same length.")

    if any(x < 0 for x in probabilities):
        raise ValueError("Probabilities can't contain negative values.")

    if not all(math.isfinite(x) for x in probabilities):
        raise ValueError("Probabilities must be finite.")

    if not math.isclose(sum(probabilities), 1.0, rel_tol=1e-9):
        raise ValueError("Sum of probabilties must be 1.")

    if not vocabulary or not probabilities:
        raise ValueError("Vocabulary and probabilities must cannot be empty.")
    
    num = rng.random()
    p = 0.0

    for token, probability in zip(vocabulary, probabilities):
        p += probability

        if p >= num:
            return token

    return vocabulary[-1]

class BigramLanguageModel:
    def __init__(self, vocabulary):
        self.transitions = {
            "cat": [0.1, 2.0, 0.5],
            "dog": [1.5, 0.2, 0.8],
            "bird": [0.3, 0.7, 1.8]
        }

        if not all(len(logits) == len(vocabulary) for logits in transitions.values()):
            raise ValueError("Vocabulary has to be in transitions.")

        if not vocabulary:
            raise ValueError("Vocabulary and transitions can't be empty.")

        self.vocabulary = vocabulary


    def get_logits(self, previous_token):
        if previous_token not in self.vocabulary:
            raise ValueError("Previous token needs to be in the vocabulary.")
        
        return self.transitions[previous_token].copy()
