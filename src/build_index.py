from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from ingest import load_and_chunk

BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR=BASE_DIR / "chroma_db"

embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

chunks=load_and_chunk()
print(f"Embedding {len(chunks)} chunks...")

vectorstore=Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory=str(DB_DIR),
)

print("Index built and saved to",DB_DIR)