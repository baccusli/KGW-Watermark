import math

def softmax(logits):
    maximum = max(logits)
    exps = [math.exp(logit - maximum) for logit in logits]
    total = sum(exps)
    return [exp / total for exp in exps]