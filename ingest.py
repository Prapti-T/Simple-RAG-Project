import os
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader, CSVLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_pinecone import PineconeVectorStore
import pinecone

# Load environment variables
load_dotenv()

PINECONE_API_KEY = os.environ["PINECONE_API_KEY"]
PINECONE_ENV = os.environ.get("PINECONE_ENVIRONMENT", "us-west1-gcp")
INDEX_NAME = os.environ.get("INDEX_NAME", "chatbot-index")
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 500))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 100))

# Initialize Pinecone
pinecone.init(api_key=PINECONE_API_KEY, environment=PINECONE_ENV)

# create index if it doesn’t exist (dimension depends on embedding model)
if INDEX_NAME not in pinecone.list_indexes():
    print(f"Creating Pinecone index '{INDEX_NAME}' ...")
    pinecone.create_index(name=INDEX_NAME, dimension=1536, metric="cosine")
else:
    print(f"Using existing Pinecone index: '{INDEX_NAME}'")

index = pinecone.Index(INDEX_NAME)

# -----------------------------------------------------
# Loaders
# -----------------------------------------------------
def load_websites(urls):
    if not urls:
        return []
    print(f"Loading from websites: {urls}")
    loader = WebBaseLoader(urls)
    return loader.load()

def load_csvs(paths):
    docs = []
    for p in paths:
        print(f"Loading CSV: {p}")
        docs.extend(CSVLoader(file_path=p).load())
    return docs

def load_pdfs(paths):
    docs = []
    for p in paths:
        print(f"Loading PDF: {p}")
        docs.extend(PyPDFLoader(file_path=p).load())
    return docs

# Text Splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
)

# Embeddings + Upsert to Pinecone
def index_documents(documents):
    if not documents:
        print("No documents to index.")
        return

    print("Creating embeddings and indexing into Pinecone...")
    embeddings = OllamaEmbeddings(model="mxbai-embed-large")  # adjust if needed
    vectorstore = PineconeVectorStore(index=index, embedding=embeddings)
    vectorstore.add_documents(documents)
    print("Successfully indexed documents into Pinecone.")

# Main Script
if __name__ == "__main__":
    # 🔧 EDIT HERE: Choose which sources to use
    USE_WIKIPEDIA = True
    USE_PDF = False
    USE_CSV = False

    website_urls = ["https://en.wikipedia.org/wiki/Retrieval-augmented_generation"]
    pdf_paths = []  # Example: ["data/sample.pdf"], replace with your own
    csv_paths = []  # Example: ["data/mydata.csv"], replace with your own

    website_docs = load_websites(website_urls) if USE_WIKIPEDIA else []
    pdf_docs = load_pdfs(pdf_paths) if USE_PDF else []
    csv_docs = load_csvs(csv_paths) if USE_CSV else []

    docs = website_docs + pdf_docs + csv_docs

    if not docs:
        print("No documents found. Enable at least one data source (PDF/CSV/Wiki).")
        exit(0)

    chunks = text_splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")

    index_documents(chunks)
    print("Done indexing.")
