
import os
import time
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

# Connect to ChromaDB
chroma_client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = chroma_client.get_collection(
    name="ai_knowledge_base"
)

# Select Gemini generation model
GENERATION_MODEL = "gemini-3.1-flash-lite"

def ask_question(question):

    print("\nSearching knowledge base...")

    # Generate question embedding
    embedding_response = gemini_client.models.embed_content(
        model="gemini-embedding-001",
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY"
        )
    )

    query_embedding = embedding_response.embeddings[0].values

    # Retrieve relevant chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(5, collection.count()),
        include=["documents", "metadatas"]
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    # Prepare retrieved context
    context_parts = []

    for i, document in enumerate(documents):
        source = metadatas[i]["source"]

        context_parts.append(
            f"Source: {source}\n{document}"
        )

    context = "\n\n".join(context_parts)

    print(f"Retrieved {len(documents)} relevant chunks.")

    # Construct RAG prompt
    prompt = f"""
You are an AI assistant that answers questions
using the provided document context.

Instructions:
1. Answer using only the provided context.
2. Do not invent facts or use outside knowledge.
3. If the answer is not available in the context,
   clearly say that the documents do not contain
   enough information to answer.
4. Give a clear and helpful answer.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    for attempt in range(3):
        try:
            response = gemini_client.models.generate_content(
                model=GENERATION_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2
                )
            )
            break

        except Exception as error:
            if "503" in str(error) and attempt < 2:
                wait_time = 5 * (2 ** attempt)
                print(f"Model busy. Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                raise

    print("\n========== RAG ANSWER ==========\n")
    print(response.text)

    print("\n========== SOURCES USED ==========")

    for source in sorted(set(m["source"] for m in metadatas)):
        print("-", source)


# Interactive question-answering loop
print("===================================")
print("       AI KNOWLEDGE ASSISTANT")
print("===================================")

while True:

    question = input("\nAsk a question (or type 'exit'): ")

    if question.strip().lower() == "exit":
        print("Thank you for using the AI Knowledge Assistant!")
        break

    if not question.strip():
        print("Please enter a question.")
        continue

    try:
        ask_question(question)

    except Exception as error:
        print("\nAn error occurred:", error)
