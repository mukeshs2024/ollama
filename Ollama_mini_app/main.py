
import ollama
from pathlib import Path

# Model configuration
language_model = "qwen3.5:2b"
embedding_model = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest"

# Load dataset
dataset_path = Path(__file__).parent / "cat-facts.txt"

with open(dataset_path, "r", encoding="utf-8") as f:
    dataset = [line.strip() for line in f if line.strip()]

print(f"Loaded {len(dataset)} cat facts.")

# Vector database
VECTOR_DB = []

def add_chunk_to_vector_db(chunk):
    response = ollama.embed(
        model=embedding_model,
        input=chunk
    )

    if response["embeddings"]:
        embedding = response["embeddings"][0]
        VECTOR_DB.append((chunk, embedding))

# Generate embeddings
print("Building vector database...")

for i, chunk in enumerate(dataset):
    add_chunk_to_vector_db(chunk)

print(f"Vector database ready: {len(VECTOR_DB)} chunks.")

# Cosine similarity
def cosine_similarity(vec1, vec2):
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5

    if norm1 == 0 or norm2 == 0:
        return 0

    return dot_product / (norm1 * norm2)

# Retriever
def retriever(query, top_k=3):
    response = ollama.embed(
        model=embedding_model,
        input=query
    )

    if not response["embeddings"]:
        return []

    query_embedding = response["embeddings"][0]
    similarities = []

    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(
            query_embedding, embedding
        )
        similarities.append((chunk, similarity))

    similarities.sort(
        key=lambda x: x[1],
        reverse=True
    )

    return [
        chunk for chunk, _ in similarities[:top_k]
    ]

# Chatbot
print("\nCat AI Chatbot is ready!")
print("Type 'exit' to close the chatbot.\n")

while True:
    query = input("Your question about cats: ").strip()

    if query.lower() in ["exit", "quit"]:
        print("Goodbye!")
        break

    if not query:
        print("Please enter a valid question.")
        continue

    # Retrieve relevant facts
    results = retriever(query)

    if not results:
        print("No relevant context found.")
        continue

    # Combine retrieved facts
    context = "\n".join(results)

    # Pass context to the LLM
    instruction_prompt = f"""
You are a helpful assistant that answers questions
about cats using only the provided context.

If the context does not contain enough information,
say you don't know.

Context:
{context}
"""

    print("\nChatbot response:")

    try:
        stream = ollama.chat(
            model=language_model,
            messages=[
                {
                    "role": "system",
                    "content": instruction_prompt
                },
                {
                    "role": "user",
                    "content": query
                }
            ],
            stream=True,
            think=False
        )

        for chunk in stream:
            print(
                chunk["message"]["content"],
                end="",
                flush=True
            )

        print("\n")

    except ollama.ResponseError as e:
        print(f"\nOllama error: {e.error}")
