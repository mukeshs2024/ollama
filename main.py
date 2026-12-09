import ollama 
language_model = "hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF" 
embedding_model = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf"
dataset = []
with open("cat-facts.txt", "r") as f:
    dataset = f.readlines()
    # print(f"Loaded {len(dataset)} cat facts from cat-facts.txt")
VECTOR_DB = []
def add_chunk_to_vector_db(chunk):
    embedding = ollama.embed(embedding_model, input=chunk)['embeddings'][0]
    VECTOR_DB.append((chunk, embedding))
for i, chunk in enumerate(dataset):
    add_chunk_to_vector_db(chunk)
    # print(f"Added chunk {i+1}/{len(dataset)} to vector database.")
def cosine_similarity(vec1, vec2):
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5
    if norm1 == 0 or norm2 == 0:
        return 0
    return dot_product / (norm1 * norm2)
def retriever(query, top_k=3):
    query_embedding = ollama.embed(embedding_model, input=query)['embeddings'][0]
    similarities = []
    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(query_embedding, embedding)
        similarities.append((chunk, similarity))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return [chunk for chunk, _ in similarities[:top_k]]
query = input("Whats Your Query about Cats? ")
results = retriever(query)
# print(f"Top {len(results)} results for query '{query}':")
# for i, result in enumerate(results):
#     print(f"{i+1}. {result.strip()}")
instruction_prompt = "You are a helpful assistant that answers questions based on the provided context. Use the retrieved chunks to formulate your answer. If the information is not sufficient, say you don't know."
stream = ollama.chat(
  model=language_model,
  messages=[
    {'role': 'system', 'content': instruction_prompt},
    {'role': 'user', 'content': query},
  ],
  stream=True,
)
print('Chatbot response:')
for chunk in stream:
  print(chunk['message']['content'], end='', flush=True)
