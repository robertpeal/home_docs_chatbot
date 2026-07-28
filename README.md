<div align="center">

# 📄 HomeDoc

**Ask questions about your own paperwork, in plain English.**

A self-hosted assistant that reads the documents in your
[Paperless-ngx](https://docs.paperless-ngx.com/) archive and answers questions about them —
with a link back to the exact document it used.

<sub>

`Python` · `FastAPI` · `LangChain` · `FAISS` · `Ollama`

</sub>

</div>

---

> **"When does my broadband contract end?"**
>
> Your contract runs until 14 August 2026, with a 30-day notice period.
>
> 📄 **Source:** [Broadband Agreement — Feb 2024](#)

Somewhere in a folder of scanned bills, statements and manuals is the answer to that
question. HomeDoc finds it for you, rather than making you remember which PDF it was in.

<!-- Drop a screenshot of the web UI here once you have one:
     ![HomeDoc on mobile](docs/screenshot.png) -->

---

## What makes it different

|  |  |
|---|---|
| 🔒 **Yours** | Runs on your own hardware. Point it at a local model and nothing leaves your network. |
| 🔗 **Cites sources** | Every answer links to the document it came from, so you can check it. |
| 🤐 **Says "I don't know"** | Weak matches are discarded rather than guessed at. It would rather decline than invent. |
| 📱 **Works on a phone** | The web UI installs to your home screen like an app. |
| 🔌 **Swappable everything** | Any Ollama or OpenAI model. Any frontend — the API speaks the OpenAI dialect. |

---

## How it works

HomeDoc is two halves: something that **reads** your documents, and something that
**answers questions** about them.

```mermaid
flowchart LR
    P[📥 Paperless-ngx]:::src -->|new documents| W[watcher]:::proc
    W -->|split & convert to vectors| DB[(🧠 Search index)]:::store
    DB --> C[pipeline]:::proc
    C --> API[🌐 API]:::proc
    API --> UI[📱 Web app]
    API --> CLI[⌨️ Terminal]
    API --> EXT[🔌 Other chat apps]

    classDef src fill:#e8f0f8,stroke:#3b6ea5
    classDef proc fill:#fff,stroke:#888
    classDef store fill:#f3ecdc,stroke:#a08a55
```

### 1. Reading your documents

A background service watches Paperless for anything new. Paperless has already done
the hard part — scanning and OCR — so HomeDoc collects the text, chops each document
into readable sections, and converts every section into a **vector**: a long list of
numbers capturing what that passage is *about*.

Similar meanings end up as similar numbers. That's what lets "broadband contract"
find a page that actually says "fibre service agreement".

This happens once per document, in the background. Nothing to trigger by hand.

### 2. Answering a question

```mermaid
sequenceDiagram
    autonumber
    participant You
    participant HomeDoc
    participant Index as 🧠 Index
    participant AI as 🤖 Model

    You->>HomeDoc: "When does my broadband contract end?"
    HomeDoc->>Index: find passages that mean this
    Index-->>HomeDoc: best matches, each scored
    Note over HomeDoc: discard the weak ones
    HomeDoc->>AI: the question + only those passages
    AI-->>HomeDoc: answer, citation, follow-ups
    HomeDoc-->>You: streamed back as it's written
```

Two details do most of the heavy lifting:

**Only relevant passages are sent.** Matches are ranked by score, and HomeDoc looks for
the point where quality falls off a cliff — keeping what's above it, dropping the rest.
If nothing clears the bar, the model is given nothing to work with and says so. This is
what stops it inventing an answer from an unrelated document.

**The model is asked to name its source.** That citation is matched back to the real
document and turned into a link, so you're never asked to take the answer on trust.

### 3. Getting an answer back

The reply streams in word by word rather than appearing all at once, with the source
as a tappable card and a few suggested follow-up questions underneath.

Because the whole pipeline sits behind a web API, the interface is interchangeable —
the built-in web app, a terminal client, or an off-the-shelf chat app pointed at it.

---

## Getting started

**You'll need:** a running [Paperless-ngx](https://docs.paperless-ngx.com/) instance,
[Ollama](https://ollama.com/), and Python 3.11+.

```bash
git clone https://github.com/robertpeal/home_docs_chatbot.git
cd home_docs_chatbot

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

ollama pull bge-m3          # turns text into vectors
ollama pull qwen2.5:7b      # writes the answers

cp .env.example .env        # then edit it — see below
```

Then start the two pieces:

```bash
python watcher.py                                          # reads your documents
uvicorn homedoc.api:app --host 0.0.0.0 --port 8100         # serves the app
```

Open **http://localhost:8100** and ask it something.

> The first run indexes everything you already have, which can take a while on a
> CPU-only machine. Subsequent runs only pick up what's new.

<details>
<summary><b>Running it as a service</b></summary>

Unit files for systemd live in [`deploy/`](deploy/). Check the paths inside them match
your install before enabling:

```bash
sudo cp deploy/home-docs-api.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now home-docs-api
journalctl -u home-docs-api -f
```

</details>

---

## Configuration

Everything lives in `.env`. The essentials:

| Setting | What it's for |
|---|---|
| `PAPERLESS_URL` · `PAPERLESS_API_TOKEN` | Where your documents are |
| `OLLAMA_URL` | Where your models are |
| `OLLAMA_CHAT_MODEL` | The model that writes answers |
| `OLLAMA_EMBEDDING_MODEL` | The model that indexes documents |
| `HOMEDOC_API_KEY` | Optional password. **Set this if it's reachable beyond your LAN** |

<details>
<summary><b>Tuning and advanced options</b></summary>

| Setting | Default | What it does |
|---|---|---|
| `CHUNK_SIZE` · `CHUNK_OVERLAP` | `8000` · `800` | How finely documents are split. See note below |
| `RETRIEVAL_K` | `10` | How many passages to consider per question |
| `GAP_THRESHOLD` | `0.12` | How aggressively weak matches are dropped |
| `PIPELINE` | `standard` | `distill` rewrites your question into keywords first |
| `OLLAMA_CHAT_URL` · `OLLAMA_EMBED_URL` | `OLLAMA_URL` | Split answering and indexing across machines |
| `POLL_INTERVAL` | `600` | Seconds between checks for new documents |

**On chunk size:** there's a ceiling on how much text can be indexed at once, and it
varies by machine. Anything over it is quietly ignored — which you'd never notice,
except that those pages stop being findable. Measure yours before changing it:

```bash
python tools/check_embed_limit.py
```

</details>

---

## What's in the box

```
watcher.py          reads Paperless and builds the index
homedoc/
  core.py           finding passages and writing answers
  api.py            the web API
  static/           the web app
tools/              handy scripts — see below
deploy/             systemd service files
```

| Tool | |
|---|---|
| `tools/chat.py` | Ask questions from a terminal |
| `tools/bench.py` | Time how fast a given model responds |
| `tools/check_embed_limit.py` | Find the safe chunk size for your machine |
| `tools/test_retriever.py` | See which passages a question actually matches |

---

## A note on privacy

HomeDoc is built for documents you'd rather not hand to a third party — bank
statements, medical letters, contracts.

With a local Ollama model, **nothing leaves your network**. If you configure a hosted
model instead, the relevant passages from your documents are sent to that provider as
part of each question. Worth knowing which mode you're in.

---

<div align="center">
<sub>Built for a shelf of paperwork that was getting hard to search.</sub>
</div>
