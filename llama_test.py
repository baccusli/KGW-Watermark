from llama_cpp import Llama
import numpy as np

llm = Llama(
    model_path="/home/baccus/Workspace/KGW_Watermark/qwen2.5-7b-instruct-q5_k_m-00001-of-00002.gguf",
    n_ctx=2048,
    n_threads=6,
    logits_all=True,
    verbose=False
)

response = llm.create_chat_completion(
    messages=[
        {"role": "user", "content": "Good evening!"}
    ],
    max_tokens=50,
    temperature=0.2
)

print(response["choices"][0]["message"]["content"])

logits = llm.scores

print("Logits shape:", logits.shape)
print("Vocabulary size:", logits.shape[1])
print("Last logits:", logits[-1][:10])

print("Evaluated tokens:", llm.n_tokens)

last_logits = llm.scores[llm.n_tokens - 1]

print("Minimum:", np.min(last_logits))
print("Maximum:", np.max(last_logits))
print("Mean:", np.mean(last_logits))
print("Standard deviation:", np.std(last_logits))

print("Highest logits:")
top_indices = np.argsort(last_logits)[-10:][::-1]

for index in top_indices:
    print(index, last_logits[index])