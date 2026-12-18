from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from ingest import load_and_chunk

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

query = "What are the characteristics of microwave propagation?"
must_contain = "line-of-sight"  

for size, overlap in [(500, 100), (800, 150), (1200, 200), (1500, 300)]:
    chunks = load_and_chunk(size, overlap)
    store = Chroma.from_documents(
        chunks, embeddings, collection_name=f"test_{size}"
    )
    results = store.similarity_search(query, k=3)
    rank = next(
        (i + 1 for i, d in enumerate(results) if must_contain in d.page_content.lower()),
        None,
    )
    print(f"size={size:5} overlap={overlap:4} chunks={len(chunks):4} -> found at rank: {rank}")