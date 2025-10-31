# RAG Chatbot — LangChain + Ollama + Pinecone + Streamlit

This repo demonstrates a Retrieval-Augmented Generation (RAG) chatbot using:

- Pinecone vector DB (semantic search)
- LangChain (retrieval + chain)
- Ollama (local LLM + embeddings)
- Streamlit UI

## Quickstart

1. Clone:

   ```
   bash
   git clone <this-repo>
   cd rag-langchain-streamlit-pinecone
   ```

2. Create venv & install:

   ```
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Fill .env based on .env.example:

   ```
   PINECONE_API_KEY (from Pinecone console)
   PINECONE_ENVIRONMENT
   OLLAMA_HOST (if using Ollama HTTP)
   OLLAMA_MODEL
   ```

4. Index documents:

   ```
   python ingest.py
   ```

5. Run Streamlit UI:

   ```
   streamlit run app.py
   ```
