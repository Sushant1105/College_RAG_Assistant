from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

def load_and_chunk(chunk_size=1000, chunk_overlap=200):
    docs = []
    for pdf in DATA_DIR.glob("*.pdf"):
        docs.extend(PyPDFLoader(str(pdf)).load())
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)

if __name__ == "__main__":
    chunks = load_and_chunk()
    print(f"Created {len(chunks)} chunks")