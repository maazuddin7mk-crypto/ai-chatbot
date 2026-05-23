# AI Chatbot with RAG

This project is a document-based AI chatbot built with Streamlit, Gemini API, and Retrieval-Augmented Generation (RAG). Users can upload one or more PDFs, the app automatically indexes them, and the chatbot answers questions using retrieved document context with source citations.

The only thing you need to add is your Gemini API key.

## Features

- Upload one or more PDF files
- Automatically index uploaded PDFs
- Optionally use the included Budget Speech 2024-2025 PDF as a sample knowledge base
- Split documents into overlapping text chunks
- Retrieve relevant context using TF-IDF similarity
- Generate context-aware answers with Gemini when an API key is configured
- Fallback extractive answer mode when no API key is available
- Show citations with file names and page numbers
- Remember recent chat history for follow-up questions
- Clean Streamlit chatbot interface with sidebar controls

## Tech Stack

- Python
- Streamlit
- scikit-learn
- pypdf
- Gemini API

## Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add your Gemini API key from Google AI Studio to `.env`:

```bash
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash-lite
```

You can get a Gemini API key from Google AI Studio.

## Run

```bash
streamlit run app.py
```

Or on macOS:

```bash
./run.command
```

## Screenshots

![Home](screenshots/home.png)

## How It Works

1. PDFs are uploaded through the sidebar, or the included sample PDF is enabled.
2. Text is extracted page by page from each PDF.
3. Text is cleaned and split into overlapping chunks.
4. A TF-IDF vector index is built from the chunks.
5. User questions are matched against the index using cosine similarity.
6. Recent chat history helps interpret follow-up questions.
7. Retrieved chunks are passed to Gemini as context.
8. The chatbot answers using the retrieved context and cites sources.

## Resume Summary

AI Chatbot (LLM & RAG) | GenAI - Streamlit

- Built a multi-PDF AI chatbot using Retrieval-Augmented Generation for context-aware responses
- Integrated PDF upload, page-aware text extraction, chunking, and similarity-based retrieval
- Added source citations, chat memory, and Gemini API prompt-engineered context injection

---

## Future Improvements

```md
## Future Improvements
- Multi-PDF querying
- Streaming responses
- Voice input
- Better citation previews