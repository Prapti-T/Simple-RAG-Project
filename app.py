import streamlit as st
from rag_utils import ask_question

st.set_page_config(layout="wide")
st.title("RAG Chatbot — LangChain + Ollama + Pinecone")

st.sidebar.header("Settings")
MAX_HISTORY = st.sidebar.number_input("Max History (turns)", 1, 10, 3)

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display chat history
for msg in st.session_state.chat_history:
    st.chat_message(msg["role"]).write(msg["content"])

# User input
prompt = st.chat_input("Ask a question...")
if prompt:
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    with st.chat_message("assistant"):
        answer = ask_question(prompt)
        st.write(answer)
        st.session_state.chat_history.append({"role": "assistant", "content": answer})

    # Trim history
    if len(st.session_state.chat_history) > MAX_HISTORY * 2:
        st.session_state.chat_history = st.session_state.chat_history[-MAX_HISTORY * 2:]
