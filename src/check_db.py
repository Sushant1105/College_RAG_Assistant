from collections import Counter
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

BASE_DIR = Path(__file__).resolve().parent.parent
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
store = Chroma(persist_directory=str(BASE_DIR / "chroma_db"), embedding_function=emb)

texts = store.get()["documents"]
print("Chunks stored:", len(texts))
dupes = {t[:60]: n for t, n in Counter(texts).items() if n > 1}
print("Chunks stored more than once:", len(dupes))
for t, n in list(dupes.items())[:5]:
    print(f"  x{n}: {t!r}")