import math

from watermark import generate_green_list

def detect_watermark(tokens, vocabulary, secret_key, gamma):
    T = len(tokens)

    G = 0
    prev_token = "<BOS>"

    for token in tokens:
        green_list = generate_green_list(vocabulary, secret_key, prev_token=prev_token, gamma=gamma)
        if token in green_list:
            G += 1
        
        prev_token = token

    z_score = (G - (gamma * T)) / (math.sqrt(T * gamma * (1 - gamma)))

    return z_score