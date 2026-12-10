import ollama
from pathlib import Path

# Model configuration (same models as the original main.py)
language_model = "qwen3.5:2b"
embedding_model = "hf.co/CompendiumLabs/bge-base-en-v1.5-gguf:latest"

# Load dataset
dataset_path = Path(__file__).parent / "cricket-facts.txt"
with dataset_path.open(encoding="utf-8") as f:
    dataset = [line.strip() for line in f if line.strip()]

# In-memory vector database
VECTOR_DB = []


def add_chunk_to_vector_db(chunk):
    response = ollama.embed(model=embedding_model, input=chunk)
    if response["embeddings"]:
        VECTOR_DB.append((chunk, response["embeddings"][0]))


def cosine_similarity(vec1, vec2):
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    norm1 = sum(a * a for a in vec1) ** 0.5
    norm2 = sum(b * b for b in vec2) ** 0.5
    if norm1 == 0 or norm2 == 0:
        return 0
    return dot_product / (norm1 * norm2)


def retriever(query, top_k=3):
    response = ollama.embed(model=embedding_model, input=query)
    if not response["embeddings"]:
        return []
    query_embedding = response["embeddings"][0]
    similarities = [
        (chunk, cosine_similarity(query_embedding, embedding))
        for chunk, embedding in VECTOR_DB
    ]
    similarities.sort(key=lambda x: x[1], reverse=True)
    return [chunk for chunk, _ in similarities[:top_k]]


def build_instruction_prompt(results):
    context = "\n".join(results)
    return f"""You are a helpful cricket AI assistant. Answer questions about
cricket using only the provided context. Cover cricket rules, formats,
players, tournaments, IPL and statistics when supported by the context.
If the context does not contain enough information, say you don't know.
Do not invent player statistics, live scores or recent results.
If the question is unrelated to cricket, politely explain your scope.

Context:
{context}
"""


def main():
    print(f"Loaded {len(dataset)} cricket facts.")
    print("Building vector database...")
    VECTOR_DB.clear()
    try:
        for chunk in dataset:
            add_chunk_to_vector_db(chunk)
    except (ollama.ResponseError, ConnectionError) as e:
        print(f"Ollama setup error: {e}")
        print("Make sure Ollama is running and both models are installed.")
        return
    print(f"Vector database ready: {len(VECTOR_DB)} chunks.")
    print("\nCricket AI Chatbot is ready!")
    print("Type 'exit' to close the chatbot.\n")

    while True:
        try:
            query = input("Your question about cricket: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if query.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        if not query:
            print("Please enter a valid question.")
            continue
        try:
            results = retriever(query)
            if not results:
                print("No relevant context found.")
                continue
            instruction_prompt = build_instruction_prompt(results)
            print("\nChatbot response:")
            stream = ollama.chat(
                model=language_model,
                messages=[
                    {"role": "system", "content": instruction_prompt},
                    {"role": "user", "content": query},
                ],
                stream=True,
                think=False,
            )
            for chunk in stream:
                print(chunk["message"]["content"], end="", flush=True)
            print("\n")
        except (ollama.ResponseError, ConnectionError) as e:
            print(f"\nOllama error: {e}")


if __name__ == "__main__":
    main()
