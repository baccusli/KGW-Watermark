import math

from watermark import generate_green_list

def detect_watermark(tokens, vocabulary, secret_key, gamma):
    T = len(tokens)

    if T == 0:
        raise ValueError("Can't detect watermark in 0 tokens.")
    if not (0 < gamma < 1):
        raise ValueError("Gamma must be between 0 and 1.")

    G = 0
    prev_token = "<BOS>"

    for token in tokens:
        if not token in vocabulary:
            raise ValueError("Not all tokens are in the vocabulary.")

        green_list = generate_green_list(vocabulary, secret_key, prev_token=prev_token, gamma=gamma)
        if token in green_list:
            G += 1
        
        prev_token = token

    z_score = (G - (gamma * T)) / (math.sqrt(T * gamma * (1 - gamma)))

    return G, T, G/T, z_score