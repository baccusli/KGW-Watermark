import random

from language_model import BigramLanguageModel
from generation import generate_text
from detector import detect_watermark

def generate_logits(vocabulary_size, rng=None):
    if rng is None:
        rng = random.Random()

    logits = []

    for _ in range (vocabulary_size + 1): # + 1 for <BOS> token
        row = []
        for _ in range(vocabulary_size):
            row.append(rng.uniform(0.1, 5.0))
        logits.append(row)

    return logits        

def generate_vocabulary(vocabulary_size, rng=None):
    if rng is None:
        rng = random.Random()

    if vocabulary_size < 2:
        raise ValueError("vocabulary_size should be at least 2.")

    logits = generate_logits(vocabulary_size, rng)

    transitions = {}
    
    transitions["<BOS>"] = logits[0]

    for i in range(vocabulary_size):
        transitions[f"tok_{i}"] = logits[i + 1]

    return transitions

def run_experiment(vocabulary_size, num_tokens):
    rng = random.Random(42)
    transitions = generate_vocabulary(vocabulary_size, rng)

    model = BigramLanguageModel(transitions)

    tokens_no_watermark = generate_text(model=model, num_tokens=num_tokens, watermark=False, secret_key="secret", rng=rng)
    tokens_watermark = generate_text(model=model, num_tokens=num_tokens, watermark=True, secret_key="secret", gamma=0.5, delta=2.0, rng=rng)

    g_no_watermark, t_no_watermark, gt_no_watermark, z_no_watermark = detect_watermark(tokens=tokens_no_watermark, vocabulary=model.vocabulary, secret_key= "secret", gamma=0.5)
    g_watermark, t_watermark, gt_watermark, z_watermark = detect_watermark(tokens=tokens_watermark, vocabulary=model.vocabulary, secret_key="secret", gamma=0.5)

    print(f"Without watermark: {g_no_watermark}, {t_no_watermark}, {gt_no_watermark}, {z_no_watermark}")
    print(f"With watermark: {g_watermark}, {t_watermark}, {gt_watermark}, {z_watermark}")

run_experiment(100, 1000)