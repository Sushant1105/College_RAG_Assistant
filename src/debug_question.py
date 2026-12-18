from pathlib import Path
from rag_chain import answer

question = input("Question: ")
gold = input("A key phrase that must be in the correct chunk: ").lower()

text, docs = answer(question)

print("\n===== RETRIEVED CHUNKS =====")
hit = False
for i, d in enumerate(docs, 1):
    found = gold in d.page_content.lower()
    hit = hit or found
    print(f"\n[{i}] {Path(d.metadata['source']).name}, page {d.metadata.get('page_label')} | contains key phrase: {found}")
    print(d.page_content[:400])

print("\n===== ANSWER =====")
print(text)

print("\n===== DIAGNOSIS =====")
if not hit:
    print("RETRIEVAL/CHUNKING problem: the right chunk was not retrieved.")
else:
    print("Retrieval OK. If the answer is wrong, it is a GENERATION problem (prompt or model).")