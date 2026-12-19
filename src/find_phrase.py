import sys
from ingest import load_and_chunk

norm = lambda s: " ".join(s.lower().split())
chunks = load_and_chunk(1000, 200)

for phrase in sys.argv[1:]:
    p = norm(phrase)
    hits = [(i, c) for i, c in enumerate(chunks) if p in norm(c.page_content)]
    print(f"\n=== '{phrase}': {len(hits)} chunk(s) ===")
    for i, c in hits[:3]:
        text = norm(c.page_content)
        pos = text.find(p)
        snippet = text[max(0, pos - 100): pos + 200]
        print(f"[chunk {i}, page {c.metadata.get('page_label')}] ...{snippet}...")