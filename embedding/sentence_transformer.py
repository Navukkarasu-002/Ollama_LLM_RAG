from sentence_transformers import SentenceTransformer

# Load the embedding model
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# Input sentence
sentence = "I love Python"

# Generate embedding
embedding = model.encode(sentence)

# Display result
print("Number of values:", len(embedding))
print("Embedding:", embedding)