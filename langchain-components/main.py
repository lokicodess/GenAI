from pathlib import Path
from dotenv import load_dotenv
import os
import logging

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# -------------------------------
# Config
# -------------------------------
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_PATH = "faiss_index"
DOC_PATH = "example.text"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def load_documents(file_path: str):
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document file not found: {file_path}")
    loader = TextLoader(str(path))
    return loader.load()


def split_documents(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    return splitter.split_documents(docs)


def create_embeddings():
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN not found. Please set it in your .env file.")
    os.environ["HF_TOKEN"] = hf_token
    return HuggingFaceEmbeddings(model_name=MODEL_NAME)


def build_vector_db(docs, embedding, persist=True):
    db = FAISS.from_documents(docs, embedding)
    if persist:
        db.save_local(INDEX_PATH)
        logging.info(f"Vector index saved to {INDEX_PATH}")
    return db


def main():
    load_dotenv()

    logging.info("Loading documents...")
    docs = load_documents(DOC_PATH)

    logging.info("Splitting documents...")
    final_docs = split_documents(docs)

    logging.info("Creating embeddings...")
    embedding = create_embeddings()

    logging.info("Building FAISS vectorstore...")
    db = build_vector_db(final_docs, embedding)

    # Query
    query = "Why do you think Ayan’s grandfather never sent the love letters, even though he kept them safe all his life?"

    retriever = db.as_retriever()
    results = retriever.get_relevant_documents(query)

    logging.info(f"Query: {query}\n")
    for i, doc in enumerate(results, start=1):
        print(f"--- Result {i} ---\n{doc.page_content}\n")


if __name__ == "__main__":
    main()
