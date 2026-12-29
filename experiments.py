import random
import statistics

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

def run_experiment(vocabulary_size, num_tokens, rng=None, repetitions=30, gamma=0.5, delta=2.0):
    if rng is None:
        rng = random.Random()

    transitions = generate_vocabulary(vocabulary_size, rng)

    model = BigramLanguageModel(transitions)

    proportions_no_watermark = []
    proportions_watermark = []
    z_watermark_list = []
    z_no_watermark_list = []

    for _ in range(repetitions):
        if repetitions > 1:
            rng = random.Random()
        tokens_no_watermark = generate_text(model=model, num_tokens=num_tokens, watermark=False, secret_key="secret", rng=rng)
        tokens_watermark = generate_text(model=model, num_tokens=num_tokens, watermark=True, secret_key="secret", gamma=gamma, delta=delta, rng=rng)

        g_no_watermark, t_no_watermark, gt_no_watermark, z_no_watermark = detect_watermark(tokens=tokens_no_watermark, vocabulary=model.vocabulary, secret_key= "wrong_secret", gamma=gamma)
        g_watermark, t_watermark, gt_watermark, z_watermark = detect_watermark(tokens=tokens_watermark, vocabulary=model.vocabulary, secret_key="wrong_secret", gamma=gamma)

        proportions_no_watermark.append(gt_no_watermark)
        proportions_watermark.append(gt_watermark)
        z_no_watermark_list.append(z_no_watermark)
        z_watermark_list.append(z_watermark)

    if repetitions == 1:
        print(f"Without watermark: {g_no_watermark}, {t_no_watermark}, {gt_no_watermark}, {z_no_watermark}")
        print(f"With watermark: {g_watermark}, {t_watermark}, {gt_watermark}, {z_watermark}")
    else:
        print("Without watermark")
        print(f"Proportion mean: ", statistics.mean(proportions_no_watermark))
        print(f"Proportion stdev: ", statistics.stdev(proportions_no_watermark))
        print(f"z score mean: ", statistics.mean(z_no_watermark_list))
        print(f"z score stdev: ", statistics.stdev(z_no_watermark_list))
        print("With watermark")
        print(f"Proportion mean: ", statistics.mean(proportions_watermark))
        print(f"Proportion stdev: ", statistics.stdev(proportions_watermark))
        print(f"z score mean: ", statistics.mean(z_watermark_list))
        print(f"z score stdev: ", statistics.stdev(z_watermark_list))

    return proportions_no_watermark, proportions_watermark, z_watermark_list, z_no_watermark_list

def test_false_positives(vocabulary_size, num_tokens, rng=None, repetitions=30, gamma=0.5):
    if rng is None:
        rng = random.Random()

    transitions = generate_vocabulary(vocabulary_size, rng)

    model = BigramLanguageModel(transitions)

    false_positives = 0

    for _ in range(repetitions):
        rng = random.Random()
        text = generate_text(model=model, num_tokens=num_tokens, watermark=False, secret_key="secret", rng=rng)
        g, t, proportion, z = detect_watermark(tokens=text, vocabulary=model.vocabulary, secret_key="secret", gamma=gamma)

        if z > 4:
            false_positives += 1

    return false_positives

print("Incorrect secret key:")
run_experiment(50, 1000)
print("")

print("False positives:")
print(test_false_positives(50, 1000))