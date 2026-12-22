from language_model import BigramLanguageModel, softmax, sample_token

def generate_text(model, num_tokens, watermark = False, secret_key = None, gamma = None, delta = None):
    if watermark:
        if any(param is None for param in (secret_key, gamma, delta)):
            raise ValueError("secret_key, gamma, and delta are required for watermark.")

    if model is None or num_tokens is None:
        raise ValueError("model and num_tokens cannot be None.")

    if num_tokens < 1:
        raise ValueError("num_tokens can't be smaller than 1.")

    text = []

    logits = model.get_logits("<BOS>")
    probabilities = softmax(logits)
    prev_token = sample_token(model.vocabulary, probabilities)
    text.append(prev_token)

    for _ in range(num_tokens - 1):
        logits = model.get_logits(prev_token)
        probabilities = softmax(logits)
        prev_token = sample_token(model.vocabulary, probabilities)

        text.append(prev_token)

    return text