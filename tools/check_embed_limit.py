"""Measure the embedding token cap of an Ollama instance, and derive a safe chunk size.

Ollama caps embedding input at its batch size, which is independent of the
context-length setting - raising num_ctx or the app's context slider does not
move it. Anything past the cap is silently dropped: the text stays in the
docstore and still reaches the LLM if its chunk is retrieved, but never
influenced the vector, so that chunk cannot be found by anything mentioned only
in its tail.

Chars-per-token varies enormously by content. OCR'd statements full of account
numbers and amounts tokenise at roughly half the density of prose, so a chunk
size derived from prose will truncate financial documents.

Usage:
    python check_embed_limit.py
    OLLAMA_URL=http://gpu-box:11434 python check_embed_limit.py
"""
import json
import os
import urllib.request

URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "bge-m3")

# Representative of the two extremes of tokenisation density in a document set.
PROSE = "The quarterly maintenance report covers routine inspection items. "
DIGITS = "01/04/2024 REF 8837291 SORT 40-12-88 ACCT 71920043 GBP 1,284.55 CR "

SIZES = (2000, 4000, 6000, 8000, 12000, 16000, 24000, 32000)


def tokens(text):
    body = {"model": MODEL, "input": text}
    req = urllib.request.Request(
        f"{URL}/api/embed",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)["prompt_eval_count"]


def measure(unit):
    """Return (token_cap, chars_per_token) by growing the input until the
    reported token count stops rising."""
    samples = []                 # (chars, tokens)
    for n in SIZES:
        text = (unit * (n // len(unit) + 1))[:n]
        samples.append((n, tokens(text)))
        if len(samples) > 1 and samples[-1][1] == samples[-2][1]:
            break

    cap = max(t for _, t in samples)
    # Density must come from a sample below the cap. The sample that first hits
    # the cap is already partially truncated, so its ratio understates density
    # and would inflate the safe size.
    below = [(n, t) for n, t in samples if t < cap]
    n, t = below[-1] if below else samples[0]
    return cap, n / t


def main():
    print(f"host  : {URL}")
    print(f"model : {MODEL}\n")

    results = {}
    for label, unit in (("prose", PROSE), ("digit-heavy (OCR)", DIGITS)):
        cap, density = measure(unit)
        safe = int(cap * density)
        results[label] = (cap, density, safe)
        print(f"{label:20} cap {cap:,} tokens   {density:.2f} chars/token   "
              f"safe up to ~{safe:,} chars")

    worst = min(safe for _, _, safe in results.values())
    # 20% headroom: real documents are denser than these synthetic samples.
    recommended = int(worst * 0.8 / 500) * 500

    print(f"\nWorst case (denser content) : ~{worst:,} chars")
    print(f"Recommended chunk_size      : {recommended:,}  (20% headroom)")
    print("\nSet this in watcher.py's RecursiveCharacterTextSplitter, then reindex:")
    print("  rm -rf documents_db/ && python watcher.py")


if __name__ == "__main__":
    main()
