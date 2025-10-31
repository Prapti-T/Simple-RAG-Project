import os
import streamlit as st
from dotenv import load_dotenv
from langchain.chat_models import ChatOllama
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain.chains import RetrievalQA
import pinecone
from langchain.memory import ConversationBufferMemory

load_dotenv()

PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]
PINECONE_ENV = os.environ.get("PINECONE_ENVIRONMENT", "us-west1-gcp")
INDEX_NAME = os.environ.get("INDEX_NAME", "chatbot-index")

pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_ENV)
index = pinecone.Index(INDEX_NAME)

st.set_page_config(layout="wide")
st.title("RAG Chatbot — LangChain + Ollama + Pinecone")

st.sidebar.header("Settings")
MODEL = st.sidebar.selectbox("Ollama Model", ["llama3.2", "deepseek-r1:1.5b"])
MAX_HISTORY = st.sidebar.number_input("Max History (turns)", 1, 10, 3)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "memory" not in st.session_state:
    st.session_state.memory = ConversationBufferMemory(return_messages=True)

# LangChain components
llm = ChatOllama(model=MODEL, streaming=False)
embeddings = OllamaEmbeddings(model="mxbai-embed-large")
vectorstore = PineconeVectorStore(index=index, embedding=embeddings)
retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})
qa = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff", retriever=retriever, return_source_documents=True)

# display history
for msg in st.session_state.chat_history:
    role = msg["role"]
    content = msg["content"]
    st.chat_message(role).write(content)

prompt = st.chat_input("Ask a question...")
if prompt:
    st.session_state.chat_history.append({"role":"user","content":prompt})
    with st.chat_message("assistant"):
        retrieved_docs = retriever.get_relevant_documents(prompt)
        if not retrieved_docs:
            answer = "No relevant documents found."
        else:
            res = qa({"query": prompt})
            answer = res.get("result") or "No answer generated."
        st.write(answer)
        st.session_state.chat_history.append({"role":"assistant","content":answer})

    # trim history
    if len(st.session_state.chat_history) > MAX_HISTORY*2:
        st.session_state.chat_history = st.session_state.chat_history[-MAX_HISTORY*2:]
