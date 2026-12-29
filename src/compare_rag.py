
import os
import time
import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

GENERATION_MODEL = "gemini-3.1-flash-lite"
EMBEDDING_MODEL = "gemini-embedding-001"

question = """
According to the document, how many tokens per second
are used as the approximate token calculation for audio input?
"""


def generate_answer(prompt):
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=GENERATION_MODEL,
                contents=prompt
            )
            return response.text
        except Exception as error:
            if attempt == 2:
                raise error

            print("Retrying after temporary API error...")
            time.sleep(5 * (attempt + 1))


# WITHOUT RAG
print("\n========== WITHOUT RAG ==========\n")

plain_answer = generate_answer(question)

print(plain_answer)


# WITH RAG
print("\n========== WITH RAG ==========\n")

chroma_client = chromadb.PersistentClient(
    path="data/chroma_db"
)

collection = chroma_client.get_collection(
    name="ai_knowledge_base"
)

embedding_response = client.models.embed_content(
    model=EMBEDDING_MODEL,
    contents=question,
    config=types.EmbedContentConfig(
        task_type="RETRIEVAL_QUERY"
    )
)

query_embedding = embedding_response.embeddings[0].values

results = collection.query(
    query_embeddings=[query_embedding],
    n_results=5
)

context = "\n\n".join(results["documents"][0])

rag_prompt = f"""
Answer the question using only the provided context.
If the answer is not present, say you cannot find it.

Context:
{context}

Question:
{question}
"""

rag_answer = generate_answer(rag_prompt)

print(rag_answer)

print("\nRetrieved Sources:")

for source in results["metadatas"][0]:
    print("-", source["source"])
