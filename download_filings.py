"""
download_filings.py: download the latest 10-K for a few companies from SEC EDGAR.
Run once; files are saved to data/raw/ and skipped if already there.
"""
import os
import time
import requests

# SEC requires a User-Agent with your name and email on every request.
HEADERS = {"User-Agent": "Roy Wang roywang0209@gmail.com"}

# Ticker -> CIK (the SEC's company ID, always 10 digits)
COMPANIES = {
    "AAPL": "0000320193",  # Apple
    "MSFT": "0000789019",  # Microsoft
    "JPM":  "0000019617",  # JPMorgan Chase
}

OUT_DIR = "data/raw"
os.makedirs(OUT_DIR, exist_ok=True)


def latest_10k(cik: str) -> dict:
    """Ask EDGAR for the company's filing list and return the newest 10-K."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    recent = resp.json()["filings"]["recent"]

    # recent is a set of parallel lists; find the first row that is a 10-K
    for i, form in enumerate(recent["form"]):
        if form == "10-K":
            return {
                "accession": recent["accessionNumber"][i],
                "date": recent["filingDate"][i],
                "doc": recent["primaryDocument"][i],
            }
    raise ValueError(f"No 10-K found for CIK {cik}")


for ticker, cik in COMPANIES.items():
    filing = latest_10k(cik)
    out_path = f"{OUT_DIR}/{ticker}_{filing['date']}_10-K.htm"

    if os.path.exists(out_path):
        print(f"Skip {ticker}: already have {out_path}")
        continue

    # Build the document URL: CIK without leading zeros, accession without dashes
    url = (
        f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/"
        f"{filing['accession'].replace('-', '')}/{filing['doc']}"
    )
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()

    with open(out_path, "wb") as f:
        f.write(resp.content)
    print(f"Saved {ticker} 10-K filed {filing['date']} -> {out_path} ({len(resp.content)//1024} KB)")

    time.sleep(0.5)  # be polite: SEC allows max 10 requests per second