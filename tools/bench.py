"""Benchmark answer latency against whichever Ollama backend is configured.

Retrieval is consistently sub-second, so time-to-first-token is what determines
whether the app feels fast. TTFT spread matters as much as the median: a good
median with a heavy tail means the model host is contended rather than slow.

Usage:
    python bench.py                        # current .env backend
    python bench.py --runs 12
    OLLAMA_CHAT_URL=http://gpu-box:11434 python bench.py --label 5090
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

# Running a script puts its own directory on sys.path, not the repo root, so
# `homedoc` would not resolve. Run from the repo root: core.py's EMBED_DB
# default ("documents_db") is a relative path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from homedoc import core  # noqa: E402

QUESTIONS = [
    "What was the Namecheap order total?",
    "What is my broadband contract end date?",
    "When was the last bank statement issued?",
    "What tyres are fitted to the Jeep?",
]


def percentile(values, p):
    ordered = sorted(values)
    idx = min(int(round((p / 100) * (len(ordered) - 1))), len(ordered) - 1)
    return ordered[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--label", default=None, help="Name for this backend in the output")
    args = ap.parse_args()

    label = args.label or getattr(core.llm, "model", "unknown")
    print(f"backend : {label}")
    print(f"chat    : {core.ollama_chat_url}")
    print(f"embed   : {core.ollama_embed_url}")
    print(f"pipeline: {core.PIPELINE}   vectors: {core.vector_db.index.ntotal}\n")

    retrieval, ttft, generation, total = [], [], [], []

    for i in range(args.runs):
        question = QUESTIONS[i % len(QUESTIONS)]
        t = None
        for event in core.ask_stream(question):
            if event["type"] == "done":
                t = event["timing"]
        if not t or t["ttft"] is None:
            print(f"  run {i+1}: no tokens returned - skipped")
            continue

        retrieval.append(t["retrieval"])
        ttft.append(t["ttft"])
        generation.append(t["generation"])
        total.append(t["total"])
        print(f"  run {i+1:2}: retrieval {t['retrieval']:5.2f}s   "
              f"ttft {t['ttft']:6.2f}s   gen {t['generation']:5.2f}s   total {t['total']:6.2f}s")

    if not ttft:
        print("\nNo successful runs.")
        return

    print(f"\n  {'stage':<12}{'min':>8}{'median':>9}{'p90':>8}{'max':>8}")
    for name, series in (("retrieval", retrieval), ("ttft", ttft),
                         ("generation", generation), ("total", total)):
        print(f"  {name:<12}{min(series):7.2f}s{statistics.median(series):8.2f}s"
              f"{percentile(series, 90):7.2f}s{max(series):7.2f}s")

    spread = max(ttft) / max(min(ttft), 0.01)
    print(f"\n  TTFT spread (max/min): {spread:.1f}x", end="  ")
    if spread > 4:
        print("- heavy tail, suggests a contended/shared host")
    else:
        print("- consistent")


if __name__ == "__main__":
    main()
