
import json
import os
import time
from pathlib import Path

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

# Initialize persistent ChromaDB
chroma_client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="ai_knowledge_base",
    metadata={"hnsw:space": "cosine"}
)

# Load document chunks
chunks_file = Path("data/chunks.json")

if not chunks_file.exists():
    raise FileNotFoundError(
        "chunks.json not found. Run chunk_documents.py first."
    )

chunks = json.loads(chunks_file.read_text(encoding="utf-8"))

if not chunks:
    raise ValueError("No chunks found in chunks.json")

# Process chunks in batches
BATCH_SIZE = 20
total_chunks = len(chunks)

print("Starting embedding generation...\n")

for start in range(0, total_chunks, BATCH_SIZE):

    batch = chunks[start:start + BATCH_SIZE]

    texts = [chunk["text"] for chunk in batch]

    # Generate document embeddings using Gemini
    response = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT"
        )
    )

    embeddings = [
        embedding.values
        for embedding in response.embeddings
    ]

    # Store chunks and embeddings in ChromaDB
    collection.upsert(
        ids=[chunk["id"] for chunk in batch],
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "source": chunk["source"],
                "word_count": chunk["word_count"]
            }
            for chunk in batch
        ]
    )

    print(
        f"Stored {min(start + len(batch), total_chunks)}"
        f"/{total_chunks} chunks"
    )

    time.sleep(1)

print("\n--------------------------------")
print("Embedding generation completed!")
print("Total chunks:", total_chunks)
print("Stored in ChromaDB:", collection.count())
print("--------------------------------")
