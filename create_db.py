import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings

load_dotenv()

FOLDER_BASE = "base"
WAY_DB = os.getenv("WAY_DB", "db")
embedding_model = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
embeddings = OpenAIEmbeddings(model=embedding_model)


def create_db():
    documents = load_documents()
    chunks = split_documents(documents)
    Chroma.from_documents(chunks, embeddings, persist_directory=WAY_DB)
    print("Banco vetorial criado com", len(chunks), "chunks.")


def load_documents():
    loader = PyPDFDirectoryLoader(FOLDER_BASE, glob="*.pdf")
    return loader.load()


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=160, length_function=len, add_start_index=True
    )
    return splitter.split_documents(documents)


if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY não encontrada. Defina no .env antes de criar a base.")
    else:
        create_db()
