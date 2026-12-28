
from pathlib import Path
import json

# File locations
INPUT_FILE = Path("data/extracted_documents.txt")
OUTPUT_FILE = Path("data/chunks.json")

# Chunk configuration
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "Extracted documents not found. Run load_documents.py first."
    )

# Read extracted document text
content = INPUT_FILE.read_text(encoding="utf-8")

# Separate individual documents
documents = content.split("DOCUMENT: ")[1:]

chunks = []

for document in documents:

    lines = document.split("\n", 1)

    source_name = lines[0].strip()
    text = lines[1] if len(lines) > 1 else ""

    # Split text into words
    words = text.split()

    start = 0
    chunk_number = 1

    while start < len(words):

        end = start + CHUNK_SIZE

        chunk_words = words[start:end]

        chunk_text = " ".join(chunk_words)

        if chunk_text.strip():

            chunks.append({
                "id": f"{source_name}_chunk_{chunk_number}",
                "source": source_name,
                "text": chunk_text,
                "word_count": len(chunk_words)
            })

        chunk_number += 1

        if end >= len(words):
            break

        # Move forward while retaining overlap
        start = end - CHUNK_OVERLAP

# Save chunks as JSON
OUTPUT_FILE.write_text(
    json.dumps(chunks, indent=4, ensure_ascii=False),
    encoding="utf-8"
)

print("Document chunking completed!")
print(f"Total documents: {len(documents)}")
print(f"Total chunks: {len(chunks)}")

print("\nFirst 3 chunks:")

for chunk in chunks[:3]:
    print("\nSource:", chunk["source"])
    print("Chunk ID:", chunk["id"])
    print("Word count:", chunk["word_count"])
    print("Preview:", chunk["text"][:250], "...")
