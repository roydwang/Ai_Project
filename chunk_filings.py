"""
chunk_filings.py: cut each 10-K section into ~300-word chunks with 50-word overlap.
Reads data/clean/*.json and writes data/chunks/*.json (one file per filing).
"""
import glob
import json
import os

IN_DIR = "data/clean"
OUT_DIR = "data/chunks"
CHUNK = 300   # words per chunk
STEP = 250    # move forward 250 words each time, so chunks overlap by 50

os.makedirs(OUT_DIR, exist_ok=True)

for path in sorted(glob.glob(f"{IN_DIR}/*.json")):
    name = os.path.basename(path)          # e.g. JPM_2026-02-14.json

    with open(path) as f:
        sections = json.load(f)

    chunks = []
    for s in sections:
        words = s["text"].split()
        for n, start in enumerate(range(0, len(words), STEP)):
            piece = words[start : start + CHUNK]
            chunks.append({
                "id": f"{s['company']}_{s['item']}_{n}",
                "text": " ".join(piece),
                "company": s["company"],
                "filed": s["filed"],
                "item": s["item"],
                "title": s["title"],
            })
            if start + CHUNK >= len(words):  # last piece reached the end; stop
                break

    with open(f"{OUT_DIR}/{name}", "w") as f:
        json.dump(chunks, f, indent=2)

    print(f"{name}: {len(sections)} sections -> {len(chunks)} chunks")