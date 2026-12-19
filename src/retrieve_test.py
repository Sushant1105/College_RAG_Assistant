# from pathlib import Path
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_chroma import Chroma

# BASE_DIR = Path(__file__).resolve().parent.parent
# DB_DIR = BASE_DIR / "chroma_db"

# embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
# vectorstore=Chroma(persist_directory=str(DB_DIR),embedding_function=embeddings)

# query=input("Ask a Question : ")
# results=vectorstore.similarity_search_with_score(query,k=4)
# for doc, score in results:
#     print(f"\nScore: {score:.3f} | {Path(doc.metadata['source']).name} | page {doc.metadata.get('page_label')}")
#     print(doc.page_content[:300])

# from rag_chain import vectorstore

# question = input("Enter your question: ")

# results = vectorstore.similarity_search_with_relevance_scores(
#     question,
#     k=4
# )

# for i, (doc, score) in enumerate(results, 1):
#     print(f"\nResult {i}")
#     print("Relevance Score:", round(score, 4))
#     print("Source:", doc.metadata.get("source"))
#     print("Page:", doc.metadata.get("page_label"))
#     print("Content:", doc.page_content[:500])
#     print("-" * 60)



from rag_chain import vectorstore

question = input("Enter your question: ")

results = vectorstore.similarity_search_with_score(
    question,
    k=4
)

for i, (doc, distance) in enumerate(results, 1):
    print(f"\nResult {i}")
    print("Distance:", round(distance, 4))
    print("Source:", doc.metadata.get("source"))
    print("Page:", doc.metadata.get("page_label"))
    print("Content:", doc.page_content[:500])
    print("-" * 60)
