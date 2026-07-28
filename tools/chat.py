"""Terminal client for HomeDoc. Talks to the API over HTTP - no pipeline here.

Deliberately thin: retrieval, prompting and parsing all live in homedoc/core.py,
so this inherits fixes automatically rather than drifting from them the way the
old standalone CLI did.

Usage:
    python tools/chat.py                          # interactive
    python tools/chat.py "what was the gas bill"  # one-shot, prints and exits

    HOMEDOC_URL=http://lxc:8100 python tools/chat.py
    HOMEDOC_API_KEY=secret python tools/chat.py

In interactive mode: type a number to ask a suggested follow-up, /new to start a
fresh conversation, /quit to leave.
"""
import json
import os
import sys

import requests

URL = os.getenv("HOMEDOC_URL", "http://localhost:8100").rstrip("/")
API_KEY = os.getenv("HOMEDOC_API_KEY")

# Colour only when attached to a terminal, so piping to a file stays clean.
if sys.stdout.isatty():
    DIM, BOLD, BLUE, RED, OFF = "\033[2m", "\033[1m", "\033[34m", "\033[31m", "\033[0m"
else:
    DIM = BOLD = BLUE = RED = OFF = ""


def headers():
    h = {"Content-Type": "application/json"}
    if API_KEY:
        h["Authorization"] = f"Bearer {API_KEY}"
    return h


def ask(question, history):
    """Stream one answer. Returns (answer, followups) or (None, []) on failure."""
    try:
        r = requests.post(
            f"{URL}/api/ask/stream",
            json={"question": question, "history": history},
            headers=headers(),
            stream=True,
            timeout=(10, 600),   # generous read timeout: a cold model can be slow
        )
    except requests.exceptions.ConnectionError:
        print(f"{RED}Cannot reach HomeDoc at {URL}{OFF}")
        print(f"{DIM}Start it with: uvicorn homedoc.api:app --host 0.0.0.0 --port 8100{OFF}")
        return None, []
    except requests.exceptions.Timeout:
        print(f"{RED}Timed out waiting for {URL}{OFF}")
        return None, []

    if r.status_code == 401:
        print(f"{RED}Unauthorized - set HOMEDOC_API_KEY{OFF}")
        return None, []
    if not r.ok:
        print(f"{RED}Server returned {r.status_code}: {r.text[:200]}{OFF}")
        return None, []

    answer, sources, followups, timing = "", [], [], {}
    status_shown = False

    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data: "):
            continue
        raw = line[6:]
        if raw == "[DONE]":
            break

        event = json.loads(raw)
        kind = event.get("type")

        if kind == "meta":
            # Transient status needs \r to erase itself, which does nothing when
            # piped - it would end up concatenated onto the answer. Terminal only.
            if sys.stdout.isatty():
                n = len(event.get("documents") or [])
                note = f"searching {n} document{'s' if n != 1 else ''}..." if n else "thinking..."
                print(f"{DIM}{note}{OFF}", end="\r", flush=True)
                status_shown = True
        elif kind == "token":
            if status_shown:
                print(" " * 40, end="\r")   # clear the status line in place
                status_shown = False
            answer += event["text"]
            print(event["text"], end="", flush=True)
        elif kind == "done":
            answer = event["answer"]
            sources = event.get("sources") or []
            followups = event.get("followups") or []
            timing = event.get("timing") or {}

    print()
    for s in sources:
        print(f"\n{BOLD}Source:{OFF} {s['title']}\n{BLUE}{s['url']}{OFF}")
    # The model already printed its numbered follow-ups as part of the answer,
    # so re-listing them here would show each one twice. Just say they are
    # selectable - the numbering is the model's own list.
    if followups and sys.stdout.isatty():
        print(f"\n{DIM}type 1-{len(followups)} to ask a follow-up{OFF}")
    if timing.get("total") is not None:
        print(f"\n{DIM}{timing['total']}s total "
              f"(retrieval {timing.get('retrieval')}s, ttft {timing.get('ttft')}s){OFF}")

    return answer, followups


def main():
    if len(sys.argv) > 1:                       # one-shot
        ask(" ".join(sys.argv[1:]), [])
        return

    try:
        health = requests.get(f"{URL}/health", timeout=10).json()
        print(f"{BOLD}HomeDoc{OFF} {DIM}{URL} | {health.get('chat_model')} | "
              f"{health.get('vectors')} vectors{OFF}")
    except Exception:
        print(f"{BOLD}HomeDoc{OFF} {DIM}{URL}{OFF}")
        print(f"{RED}Warning: /health unreachable - the service may be down{OFF}")

    print(f"{DIM}/new to reset, /quit to exit{OFF}\n")

    history, followups = [], []
    while True:
        try:
            q = input(f"{BOLD}> {OFF}").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return

        if not q:
            continue
        if q in ("/quit", "/exit", "quit", "exit"):
            return
        if q == "/new":
            history, followups = [], []
            print(f"{DIM}new conversation{OFF}\n")
            continue
        # A bare number picks one of the suggested follow-ups.
        if q.isdigit():
            if 1 <= int(q) <= len(followups):
                q = followups[int(q) - 1]
                print(f"{DIM}{q}{OFF}")
            else:
                # Otherwise it would be sent verbatim as the question "4".
                print(f"{DIM}no follow-up {q}"
                      f"{f' (1-{len(followups)} available)' if followups else ''}{OFF}\n")
                continue

        print()
        answer, followups = ask(q, history)
        print()
        if answer:
            history.append({"role": "user", "content": q})
            history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
