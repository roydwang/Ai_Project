"""
tiny_rag.py: the smallest useful RAG bot.

The five steps of RAG, in order:
  1. CHUNK     - cut documents into small pieces
  2. EMBED     - turn each chunk into a vector (a list of numbers)
  3. STORE     - save the vectors plus the chunk text in a vector database
  4. RETRIEVE  - embed the question, find the nearest chunks
  5. GENERATE  - give those chunks plus the question to the LLM, which writes the answer

Setup (personal laptop only, inside your .venv):
  pip install chromadb google-genai "tokenizers<1.0"
  # tokenizers 1.0 breaks Chroma's built-in embedding model, so stay below 1.0
  export GEMINI_API_KEY="your-key"        # free key from Google AI Studio
  python tiny_rag.py

The documents below are made up. Never use real work docs here
(on the free tier, Google may use what you send to improve its models).
"""

import chromadb
from google import genai
from google.genai import types

import time
from google.genai import errors
from dotenv import load_dotenv
load_dotenv()

# Models to try, in order. If one is busy (503) or not found (404), the
# script moves to the next. Edit this list with names from AI Studio.
MODELS = ["gemini-3.5-flash", "gemini-4-hydrogen", "gemini-2.5-flash"]

# ---------------------------------------------------------------------------
# Fake pipeline docs (invented, for practice)
# ---------------------------------------------------------------------------
DOCS = {
    "orders_pipeline.md": """
The orders pipeline runs every day at 2:00 a.m. ET. It reads raw order files from S3.

Files land in the raw layer first. A Spark job cleans them and writes to the trusted layer.

If the upstream team sends no file by 3:00 a.m., the pipeline raises a 'missing file' alert.
""",
    "completeness_checks.md": """
The completeness check compares the list of order IDs the producer sent with the IDs in the refined table.

Any ID that is in the producer list but not in the refined table is reported as missing.

Snapshot datasets are checked in full. Incremental datasets are checked only for the latest day.
""",
    "on_call.md": """
On-call engineers should first check the alert dashboard.

For a 'missing file' alert, contact the upstream team before rerunning anything.

Reruns are safe because the pipeline uses MERGE, so duplicates are not created.
""",
}


# ---------------------------------------------------------------------------
# Step 1: CHUNK
# Simplest strategy: one paragraph = one chunk.
# Real projects cut by size (e.g. ~500 tokens) or by section heading.
# ---------------------------------------------------------------------------
def chunk(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip()]


# ---------------------------------------------------------------------------
# Steps 2 + 3: EMBED and STORE
# Chroma's default embedding model (a small local model) does step 2 for us
# when we call .add(). The first run downloads that model (about 80 MB).
# ---------------------------------------------------------------------------
db = chromadb.Client()  # in-memory; use PersistentClient(path="db") to keep it
collection = db.create_collection("pipeline_docs")

for filename, text in DOCS.items():
    chunks = chunk(text)
    collection.add(
        ids=[f"{filename}#{i}" for i in range(len(chunks))],  # unique ID per chunk
        documents=chunks,                                       # text gets embedded
        metadatas=[{"source": filename} for _ in chunks],       # for citations
    )

print(f"Stored {collection.count()} chunks.\n")


# ---------------------------------------------------------------------------
# Step 4: RETRIEVE
# Chroma embeds the question with the SAME embedding model,
# then returns the n chunks whose vectors are closest.
# ---------------------------------------------------------------------------
def retrieve(question: str, n: int = 3) -> list[dict]:
    results = collection.query(query_texts=[question], n_results=n)
    return [
        {"text": doc, "source": meta["source"], "distance": dist}
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        )
    ]


# ---------------------------------------------------------------------------
# Step 5: GENERATE
# Put the retrieved chunks in the prompt. Tell the model to answer only
# from them and to say so when they don't contain the answer.
# ---------------------------------------------------------------------------
llm = genai.Client()  # reads GEMINI_API_KEY from the environment


def answer(question: str) -> str:
    chunks = retrieve(question)

    # Print what was retrieved so you can see the 'librarian' step working
    # (printed before the LLM call, so you see it even if the LLM fails)
    print("Retrieved chunks:")
    for c in chunks:
        print(f"  {c['distance']:.3f}  [{c['source']}] {c['text'][:60]}...")

    context = "\n\n".join(f"[{c['source']}]\n{c['text']}" for c in chunks)

    # Try each model; on a busy or missing model, wait briefly and try the next
    for model in MODELS:
        try:
            response = llm.models.generate_content(
                model=model,
                contents=f"Documents:\n{context}\n\nQuestion: {question}",
                config=types.GenerateContentConfig(
                    system_instruction=(
                        
                        "Answer only from the provided documents. "
                        "Cite the source file in brackets. "
                        "If the documents don't contain the answer, say you don't know."
                    ),
                    temperature=0,
                ),
            )
            break
        except Exception as e:
            print(f"  {model} failed ({type(e).__name__}), trying next model...")
            time.sleep(2)
    else:
        return "All models failed. Wait a few minutes and run it again."

    usage = response.usage_metadata
    print(f"Model: {model} | Tokens: {usage.prompt_token_count} in, {usage.candidates_token_count} out")
    return response.text


if __name__ == "__main__":
    for q in [
        "What should I do if the upstream file is missing?",
        "Is it safe to rerun the pipeline?",
        "What's the CEO's favorite color?",  # not in the docs: should say "I don't know"
    ]:
        print(f"\nQ: {q}")
        print(f"A: {answer(q)}")



# ---------------------------------------------------------------------------
# EVAL: test set
# ---------------------------------------------------------------------------
TESTS = [
    # normal questions
    {"q": "What should I do if the upstream file is missing?", "source": "on_call.md", "must": "upstream team"},
    {"q": "When does the orders pipeline raise a missing file alert?", "source": "orders_pipeline.md", "must": "3:00"},
    {"q": "What time does the orders pipeline run?", "source": "orders_pipeline.md", "must": "2:00"},
    {"q": "Where does the orders pipeline read raw files from?", "source": "orders_pipeline.md", "must": "S3"},
    {"q": "What should on-call engineers check first?", "source": "on_call.md", "must": "dashboard"},
    {"q": "How are incremental datasets checked?", "source": "completeness_checks.md", "must": "latest day"},
    # reworded: different words from the docs
    {"q": "Can I rerun without making duplicates?", "source": "on_call.md", "must": "MERGE"},
    {"q": "How do we find order IDs that never made it to the final table?", "source": "completeness_checks.md", "must": "missing"},
    {"q": "Where does the cleaned data end up?", "source": "orders_pipeline.md", "must": "trusted"},
    # unanswerable: should say "I don't know"
    {"q": "What's the CEO's favorite color?", "source": None, "must": "don't know"},
    {"q": "What is the on-call engineer's phone number?", "source": None, "must": "don't know"},
]

# ---------------------------------------------------------------------------
# EVAL 1: retrieval. Did the right file show up in the top 3 chunks?
# ---------------------------------------------------------------------------
print("\n=== Retrieval ===")
hits = 0
sourced = [t for t in TESTS if t["source"]]
for t in sourced:
    res = collection.query(query_texts=[t["q"]], n_results=3)
    sources = [m["source"] for m in res["metadatas"][0]]
    ok = t["source"] in sources
    hits += ok
    print("PASS" if ok else "FAIL", t["q"], sources)
print(f"Retrieval: {hits} out of {len(sourced)}")

# ---------------------------------------------------------------------------
# EVAL 2: answers. Does the answer contain the expected words?
# ---------------------------------------------------------------------------
print("\n=== Answers ===")
correct = 0
for t in TESTS:
    a = answer(t["q"])
    ok = t["must"].lower() in a.lower()
    correct += ok
    print("PASS" if ok else "FAIL", t["q"], "->", a)
print(f"Answers: {correct} out of {len(TESTS)}")