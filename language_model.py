import math
import random

def softmax(logits):
    maximum = max(logits)
    exps = [math.exp(logit - maximum) for logit in logits]
    total = sum(exps)
    return [exp / total for exp in exps]

def sample_token(vocabulary, probabilities, rng):
    if len(vocabulary) != len(probabilities):
        raise ValueError("Vocabulary and probabilities must have the same length.")
    
    num = rng.random()
    p = 0.0

    for token, probability in zip(vocabulary, probabilities):
        p += probability

        if p >= num:
            return token

    return vocabulary[-1]