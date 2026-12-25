import random
import hashlib

def generate_green_list(vocabulary, secret_key, previous_token, gamma):
    if gamma >= 1 or gamma <= 0:
        raise ValueError("gamma must be between 0 and 1")

    if not vocabulary:
        raise ValueError("The vocabulary can't be empty")
    b = f"{secret_key}:{previous_token}".encode()
    digest = hashlib.sha256(b).digest()
    seed = int.from_bytes(digest, byteorder="big")

    rng = random.Random(seed)
    
    vocabulary = list(vocabulary)
    num_green = int(len(vocabulary) * gamma)
    shuffled = vocabulary.copy()
    rng.shuffle(shuffled)
    green_list = shuffled[:num_green]

    return green_list

def apply_watermark(logits, vocabulary, green_list, delta):
    p = list(zip(vocabulary, logits))
    p_watermarked = []

    for token, logit in p:
        if token in green_list:
            logit += delta
        p_watermarked.append((token, logit))

    return [logit for token, logit in p_watermarked]