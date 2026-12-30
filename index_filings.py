"""
index_filings.py: load all chunks into a Chroma database saved on disk.
Reads data/chunks/*.json and writes the database to data/chroma/.
Run it once; after that, other scripts open the same database without re-embedding.
"""
import glob
import json

import chromadb

DB_DIR = "data/chroma"
BATCH = 200   # chunks per add() call

client = chromadb.PersistentClient(path=DB_DIR)   # saves to disk, not memory
collection = client.get_or_create_collection("filings")

# Gather every chunk from every filing
chunks = []
for path in sorted(glob.glob("data/chunks/*.json")):
    with open(path) as f:
        chunks.extend(json.load(f))
print(f"Loaded {len(chunks)} chunks")

# Add in batches. upsert = insert new IDs, overwrite existing ones,
# so running this script twice doesn't create duplicates.
for i in range(0, len(chunks), BATCH):
    batch = chunks[i : i + BATCH]
    collection.upsert(
        ids=[c["id"] for c in batch],
        documents=[c["text"] for c in batch],
        metadatas=[
            {"company": c["company"], "item": c["item"],
             "filed": c["filed"], "title": c["title"]}
            for c in batch
        ],
    )
    print(f"  indexed {min(i + BATCH, len(chunks))}/{len(chunks)}")

print(f"Done. Collection now holds {collection.count()} chunks.")

# Quick check: same question, with and without a metadata filter
question = "What are the main risks to the business?"
for label, where in [
    ("no filter", None),
    ("JPM + Item 1A only", {"$and": [{"company": "JPM"}, {"item": "1A"}]}),
]:
    res = collection.query(query_texts=[question], n_results=3, where=where)
    print(f"\n{label}:")
    for doc_id, doc in zip(res["ids"][0], res["documents"][0]):
        print(f"  {doc_id}: {doc[:80]}...")