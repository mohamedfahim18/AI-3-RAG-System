
import os

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load API key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found in .env")

# Initialize Gemini
gemini_client = genai.Client(api_key=api_key)

# Connect to existing ChromaDB
chroma_client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = chroma_client.get_collection(
    name="ai_knowledge_base"
)

if collection.count() == 0:
    raise ValueError("No documents found in ChromaDB.")

# Get user question
question = input("\nEnter your question: ")

if not question.strip():
    raise ValueError("Question cannot be empty.")

# Convert question into an embedding
response = gemini_client.models.embed_content(
    model="gemini-embedding-001",
    contents=question,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY"
    )
)

query_embedding = response.embeddings[0].values

# Search for the 5 most relevant chunks
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=min(5, collection.count()),
    include=["documents", "metadatas", "distances"]
)

# Display retrieved results
print("\n========== RETRIEVED DOCUMENT CHUNKS ==========")

for i, document in enumerate(results["documents"][0]):
    metadata = results["metadatas"][0][i]
    distance = results["distances"][0][i]

    print(f"\nResult {i + 1}")
    print("Source:", metadata["source"])
    print("Distance:", round(distance, 4))
    print("Content:")
    print(document[:1000])
    print("-" * 60)
