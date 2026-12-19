import json
from pathlib import Path
from ingest import load_and_chunk

BASE_DIR = Path(__file__).resolve().parent.parent
tests = json.loads((BASE_DIR / "eval_set.json").read_text(encoding="utf-8"))

norm = lambda s: " ".join(s.lower().split())
texts = [norm(c.page_content) for c in load_and_chunk(1000, 200)]

for i, t in enumerate(tests, 1):
    if t["type"] != "answerable":
        continue
    for p in t["key_phrases"]:
        n = sum(norm(p) in x for x in texts)
        status = "OK     " if n else "MISSING"
        print(f"{i:2}. [{status}] '{p}' in {n} chunk(s) | {t['question'][:55]}")