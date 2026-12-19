import csv
import json
import time
from pathlib import Path
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rag_chain import answer, llm

BASE_DIR = Path(__file__).resolve().parent.parent
FALLBACK = "couldn't find this"

# LLM judge: compares the system's answer with your expected answer
judge_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a strict grader. Compare the ANSWER with the EXPECTED answer "
     "for the QUESTION. Reply with exactly one word: CORRECT if the answer "
     "contains the key facts of the expected answer and does not contradict "
     "it, otherwise INCORRECT."),
    ("human", "QUESTION: {q}\nEXPECTED: {e}\nANSWER: {a}"),
])
judge = judge_prompt | llm | StrOutputParser()

def normalize(text):
    return " ".join(text.lower().split())

def retrieval_rank(docs, phrases):
    """Return 1-based rank of first chunk containing any key phrase, else None."""
    for i, d in enumerate(docs, 1):
        content = normalize(d.page_content)
        if any(normalize(p) in content for p in phrases):
            return i
    return None

def ask_with_retry(question, tries=3):
    for attempt in range(tries):
        try:
            return answer(question)
        except Exception as e:
            print(f"  error ({e}); retrying...")
            time.sleep(5 * (attempt + 1))
    return "ERROR", []

tests = json.loads((BASE_DIR / "eval_set.json").read_text(encoding="utf-8"))
rows = []

for t in tests:
    text, docs = ask_with_retry(t["question"])
    row = {"question": t["question"], "type": t["type"], "answer": text}

    if t["type"] == "answerable":
        rank = retrieval_rank(docs, t["key_phrases"])
        verdict = judge.invoke({"q": t["question"], "e": t["expected"], "a": text})
        row["rank"] = rank
        row["retrieval_hit"] = rank is not None
        row["answer_correct"] = verdict.strip().upper().startswith("CORRECT")
    else:
        row["rank"] = None
        row["retrieval_hit"] = None
        row["answer_correct"] = FALLBACK in text.lower()  # correct = it refused

    rows.append(row)
    print(f"{'OK ' if row['answer_correct'] else 'BAD'} | rank={row['rank']} | {t['question'][:70]}")
    time.sleep(2)  # stay under free-tier rate limits

# ---- Summary ----
ans = [r for r in rows if r["type"] == "answerable"]
oos = [r for r in rows if r["type"] == "out_of_scope"]

hit = sum(r["retrieval_hit"] for r in ans) / max(len(ans), 1)
mrr = sum((1 / r["rank"]) if r["rank"] else 0 for r in ans) / max(len(ans), 1)
acc = sum(r["answer_correct"] for r in ans) / max(len(ans), 1)
refusal = sum(r["answer_correct"] for r in oos) / max(len(oos), 1)

print("\n===== RESULTS =====")
print(f"Hit@4 (retrieval):        {hit:.0%}")
print(f"MRR:                      {mrr:.2f}")
print(f"Answer accuracy:          {acc:.0%}")
print(f"Correct refusal rate:     {refusal:.0%}")

# Save details for your README and for debugging failures
with open(BASE_DIR / "eval_results.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
print("Details saved to eval_results.csv")