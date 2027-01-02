import token

from llama_cpp import Llama
import numpy as np

llm = Llama(
    model_path="/home/baccus/Workspace/KGW_Watermark/qwen2.5-7b-instruct-q5_k_m-00001-of-00002.gguf",
    n_ctx=2048,
    n_threads=6,
    logits_all=True,
    verbose=False
)

# response = llm.create_chat_completion(
#     messages=[
#         {"role": "user", "content": "Good evening!"}
#     ],
#     max_tokens=50,
#     temperature=0.2
# )

# print(response["choices"][0]["message"]["content"])

# logits = llm.scores

# print("Logits shape:", logits.shape)
# print("Vocabulary size:", logits.shape[1])
# print("Last logits:", logits[-1][:10])

# print("Evaluated tokens:", llm.n_tokens)

# last_logits = llm.scores[llm.n_tokens - 1]

# print("Minimum:", np.min(last_logits))
# print("Maximum:", np.max(last_logits))
# print("Mean:", np.mean(last_logits))
# print("Standard deviation:", np.std(last_logits))

# print("Highest logits:")
# top_indices = np.argsort(last_logits)[-10:][::-1]

# for index in top_indices:
#     print(index, last_logits[index])

prompt = "Artificial intelligence is"

# Convert prompt into UTF-8 bytes and turns into token IDs
tokens = llm.tokenize(prompt.encode("utf-8"))
print(prompt, end="", flush=True)


# Clears internal KV cache
llm.reset()

# Computes logits for the tokens
llm.eval(tokens)

max_tokens = 500
generated_tokens = []

for _ in range(max_tokens):
    # Sample next token ID using logits
    next_token = llm.sample()

    generated_tokens.append(next_token)

    token_str = llm.detokenize([next_token]).decode("utf-8")
    print(token_str, end="", flush=True)

    llm.eval([next_token])

# # Get logits for last token
# logits = llm.scores[llm.n_tokens - 1]

# print("Tokens:", tokens)
# print("Logits:", logits)
# print("Logits shape:", logits.shape)

# # Sample next token ID using logits
# next_token = llm.sample()

# print("Next token ID:", next_token)

# # Convert token ID back to string
# token_str = llm.detokenize([next_token]).decode("utf-8")
# generated_tokens.append(token_str)
# print("Next token:", token_str)
