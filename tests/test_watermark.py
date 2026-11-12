from watermark import generate_green_list, apply_watermark

import math

def tesw_green_list():
    vocabulary = ["cat", "dog", "bird", "fish", "tree", "house"]

    a = generate_green_list(vocabulary, "secret", "cat", 0.5)
    b = generate_green_list(vocabulary, "secret", "cat", 0.5)

    print(a)
    print(b)
    print(a == b)

def test_logits():
    vocabulary = ["cat", "dog", "bird", "fish", "tree", "house"]
    logits = [2.0, 1.5, 1.0, 0.5, 0.2, 0.1]
    gamma = 0.5
    green_list = generate_green_list(vocabulary, "secret", "cat", gamma)
    delta = 2.0
    original = logits.copy()

    logits_wm = apply_watermark(logits, vocabulary, green_list, delta)

    assert original == logits, f"Input logits shouldn't be modified."

    assert len(green_list) == int(len(vocabulary) * gamma), f"Expected green list to be {int(len(vocabulary * delta))} long, was {len(green_list)} long."
    
    for token, logit_orig, logit_wm in zip(vocabulary, logits, logits_wm):
        if token in green_list:
            assert math.isclose(logit_wm, logit_orig + delta), f"Expected {logit_orig + delta} for '{token}', got {logit_wm}."
        else:
            assert math.isclose(logit_wm, logit_orig), f"For red list token '{token}' logit should remain {logit_orig}, got {logit_wm}."