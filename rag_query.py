
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Step 1: Read document
with open("data.txt", "r", encoding="utf-8") as f:
    text = f.read()

# Step 2: Split text into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = splitter.split_text(text)

# Step 3: Create embeddings
embeddings = []

for chunk in chunks:
    result = ollama.embeddings(
        model="nomic-embed-text",
        prompt=chunk
    )
    embeddings.append(result["embedding"])

print(f"Documents indexed! Total chunks: {len(chunks)}")


# Step 4: Ask a question
question = input("\nAsk a question: ")

# Step 5: Generate question embedding
query_result = ollama.embeddings(
    model="nomic-embed-text",
    prompt=question
)

query_embedding = query_result["embedding"]


# Step 6: Calculate similarity using Python
distances = []

for i, embedding in enumerate(embeddings):

    distance = sum(
        (a - b) ** 2
        for a, b in zip(query_embedding, embedding)
    )

    distances.append((distance, i))


# Step 7: Retrieve top 2 chunks
distances.sort()

top_chunks = distances[:2]

context = "\n".join(
    chunks[index] for distance, index in top_chunks
)
print("\nRetrieved Context:\n")
print(context)

# Step 8: Create prompt
prompt = f"""
You are a document-based question answering assistant.

STRICT RULES:
1. Answer ONLY using the provided context.
2. Do not use your own general knowledge.
3. Do not provide outside information.
4. If the answer is not available in the context,
   reply exactly: "Answer not found in the document."
5. Do not add unrelated information.

Context:
{context}

Question:
{question}

Answer:
"""


# Step 9: Generate answer
response = ollama.chat(
    model="llama3.2:latest",
    messages=[
        {"role": "user", "content": prompt}
    ]
)


# Step 10: Display answer
print("\nAnswer:\n")
print(response["message"]["content"])
