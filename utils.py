import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]
INDEX_NAME = os.environ.get("INDEX_NAME", "chatbot-index")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen2.5:0.5b")

pc = Pinecone(api_key=PINECONE_API_KEY)
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=1024,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )
index = pc.Index(INDEX_NAME)

llm = ChatOllama(model=LLM_MODEL, streaming=False)
embeddings = OllamaEmbeddings(model="mxbai-embed-large")
vectorstore = PineconeVectorStore(index=index, embedding=embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

def ask_question(query: str) -> str:
    if not query:
        return "Please enter a question."
    
    docs = vectorstore.similarity_search(query, k=4)
    if not docs:
        return "No relevant documents found."
    
    context_text = "\n".join([d.page_content for d in docs])
    prompt_text = f"Question: {query}\n\nContext:\n{context_text}"
    
    response = llm.invoke(prompt_text)
    return response.content