"""
clean_filings.py: turn raw 10-K HTML into clean text, split by section.
Reads data/raw/*.htm and writes data/clean/*.json (one file per filing).
"""
import glob
import json
import os
import re

from bs4 import BeautifulSoup

RAW_DIR = "data/raw"
OUT_DIR = "data/clean"
os.makedirs(OUT_DIR, exist_ok=True)

# A heading line looks like "Item 1A. Risk Factors" or "ITEM 7"
HEADING = re.compile(r"^item\s+(\d{1,2}[abc]?)\b[\s.:\-–—]*(.*)$", re.IGNORECASE)


def html_to_text(html: str) -> str:
    """Strip tags, scripts and the hidden XBRL header; keep one line per block."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    text = text.replace("\xa0", " ")  # non-breaking spaces are everywhere in 10-Ks
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return "\n".join(line for line in lines if line)


def split_sections(text: str) -> list[dict]:
    """
    Find every 'Item X' heading, then cut the text between headings.
    Each heading appears twice: in the table of contents (short) and
    for the real section (long). So keep the LONGEST version of each item.
    """
    lines = text.split("\n")
    heads = []
    for i, line in enumerate(lines):
        m = HEADING.match(line)
        if m and len(line) < 120:  # real headings are short lines
            item = m.group(1).upper()
            title = line if m.group(2) else f"Item {item}"
            heads.append((i, item, title))

    best = {}
    for n, (start, item, title) in enumerate(heads):
        end = heads[n + 1][0] if n + 1 < len(heads) else len(lines)
        body = "\n".join(lines[start + 1:end]).strip()
        if item not in best or len(body) > len(best[item]["text"]):
            best[item] = {"item": item, "title": title, "text": body}
    return list(best.values())


for path in sorted(glob.glob(f"{RAW_DIR}/*.htm")):
    name = os.path.basename(path)          # e.g. AAPL_2026-10-30_10-K.htm
    ticker, filed = name.split("_")[:2]

    with open(path, encoding="utf-8", errors="ignore") as f:
        text = html_to_text(f.read())
    sections = split_sections(text)
    for s in sections:
        s.update(company=ticker, filed=filed, words=len(s["text"].split()))

    out_path = f"{OUT_DIR}/{ticker}_{filed}.json"
    with open(out_path, "w") as f:
        json.dump(sections, f, indent=2)

    print(f"\n{ticker} {filed}: {len(sections)} sections -> {out_path}")
    for s in sections:
        print(f"  Item {s['item']:<4} {s['words']:>7,} words  {s['title'][:60]}")