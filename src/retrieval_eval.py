
import json
from pathlib import Path
from rag_chain import vectorstore

BASE_DIR = Path(__file__).resolve().parent.parent
tests = json.loads(
    (BASE_DIR / "eval_set.json").read_text(encoding="utf-8")
)


def normalize(text):
    return " ".join(text.lower().split())

def find_rank(docs, phrases):
    for i, doc in enumerate(docs, 1):
        content = normalize(doc.page_content)
        if any(normalize(p) in content for p in phrases):
            return i
    return None

answerable = []
out_of_scope = []

for t in tests:
    question = t["question"]
    

    results = vectorstore.similarity_search_with_score(
        question,
        k=4
    )

    docs = [doc for doc, distance in results]
    distances = [distance for doc, distance in results]
    

    print("\n" + "=" * 65)
    print("Question:", question)
    print("Type:", t["type"])
    print("Best distance:", round(distances[0], 4))

    for i, (doc, distance) in enumerate(results, 1):
        print(
            f"Rank {i} | Distance: {distance:.4f} | "
            f"Page: {doc.metadata.get('page_label')}"
        )

    if t["type"] == "answerable":
        rank = find_rank(docs, t["key_phrases"])
        answerable.append(rank)

        print("Relevant chunk rank:", rank)

    else:
        out_of_scope.append(distances[0])

found = sum(rank is not None for rank in answerable)
total = len(answerable)

mrr = sum(
    1 / rank if rank is not None else 0
    for rank in answerable
) / max(total, 1)

print("\n========== RETRIEVAL SUMMARY ==========")
print(f"Answerable questions: {total}")
print(f"Hit@4: {found}/{total} = {found/max(total,1):.2%}")
print(f"MRR: {mrr:.3f}")

print("\nOut-of-scope best distances:")
for distance in out_of_scope:
    print(round(distance, 4))
