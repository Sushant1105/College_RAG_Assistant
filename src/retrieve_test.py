from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent.parent
DB_DIR = BASE_DIR / "chroma_db"

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore=Chroma(persist_directory=str(DB_DIR),embedding_function=embeddings)

query=input("Ask a Question : ")
results=vectorstore.similarity_search_with_score(query,k=4)
for doc, score in results:
    print(f"\nScore: {score:.3f} | {Path(doc.metadata['source']).name} | page {doc.metadata.get('page_label')}")
    print(doc.page_content[:300])