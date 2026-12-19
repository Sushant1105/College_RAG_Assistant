import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

BASE_DIR=Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR/".env")
DB_DIR=BASE_DIR/"chroma_db"

embeddings=HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore=Chroma(persist_directory=str(DB_DIR),embedding_function=embeddings)
retriever=vectorstore.as_retriever(search_kwargs={"k":4})

llm=ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"), temperature=0)
# def get_llm():
#     provider = os.getenv("LLM_PROVIDER", "groq")
#     if provider == "ollama":
#         from langchain_ollama import ChatOllama
#         return ChatOllama(
#             model=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
#             temperature=0,
#             num_ctx=4096,   # room for 4 chunks plus the question
#         )
#     from langchain_groq import ChatGroq
#     return ChatGroq(
#         model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
#         temperature=0,
#     )

# llm = get_llm()

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a college assistant. Answer ONLY using the context below. "
     "If the context does not contain the answer, reply exactly: "
     "\"I couldn't find this in the provided documents.\" "
     "Be concise. Do not use outside knowledge."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])
def format_docs(docs):
    return "\n\n".join(
        f"[Source: {Path(d.metadata['source']).name}, page {d.metadata.get('page_label')}]\n{d.page_content}"
        for d in docs
    )
def answer(question: str):
    docs = retriever.invoke(question)
    chain = prompt | llm | StrOutputParser()
    text = chain.invoke({"context": format_docs(docs), "question": question})
    return text, docs

if __name__ == "__main__":
    while True:
        q = input("\nAsk (or 'quit'): ")
        if q.lower() == "quit":
            break
        text, docs = answer(q)
        print("\nAnswer:", text)
        print("\nSources:")
        for d in docs:
            print(f"- {Path(d.metadata['source']).name}, page {d.metadata.get('page_label')}")