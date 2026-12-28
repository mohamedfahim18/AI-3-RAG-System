# AI-3: Retrieval-Augmented Generation (RAG) System

## Project Overview

This project implements a Retrieval-Augmented Generation (RAG) system using Python, Gemini API, and ChromaDB.

It retrieves relevant information from a collection of AI-related PDF documents and uses that information to generate context-aware answers.

## Knowledge Base

The system uses 6 PDF documents related to AI, RAG, embeddings,
AI agents, and retrieval concepts.

- Total documents: 6
- Total pages: 57
- Chunk size: 500 words
- Overlap: 80 words
- Vector database: ChromaDB

## Technologies Used

- Python
- Google Gemini API
- Gemini Embedding Model
- ChromaDB
- PyPDF
- Python Dotenv

## Features

- PDF document ingestion
- Text extraction from multiple PDFs
- Document chunking with overlap
- Text embedding generation
- Vector storage using ChromaDB
- Semantic similarity search
- Context-based answer generation
- RAG vs. Without RAG comparison

## Setup Instructions

1. Clone this repository.
2. Install the required dependencies:

   `pip install -r requirements.txt`

3. Create a `.env` file and add your Gemini API key:

   `GEMINI_API_KEY=your_api_key`

4. Run the scripts in this order:

   `python src/load_documents.py`

   `python src/chunk_documents.py`

   `python src/store_embeddings.py`

   `python src/retrieve_documents.py`

   `python src/ask_rag.py`

5. Run the comparison:

   `python src/compare_rag.py`



## RAG vs Without RAG Comparison

### Test Question
According to the document, how many tokens per second are used as the approximate token calculation for audio input?

### Without RAG
The LLM could not answer because the document was not provided in the prompt.

### With RAG
The RAG system retrieved relevant chunks from the knowledge base and generated the correct answer:

**Answer:** 32 tokens per second.

### Retrieved Sources
- ai_agents.pdf
- gemini_embeddings.pdf

### Observation
Without RAG, the LLM could not access the document-specific information.
With RAG, relevant document chunks were retrieved from ChromaDB and
provided as context to the LLM, enabling it to answer correctly.