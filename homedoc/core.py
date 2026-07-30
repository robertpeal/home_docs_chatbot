"""The HomeDoc retrieval + answer pipeline.

This is the single source of truth for retrieval, prompting, and response
parsing. Frontends should talk to `homedoc.api` over HTTP rather than importing
this directly, so the UI can be swapped without touching the pipeline.
"""
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI

load_dotenv()

# --- Config ----------------------------------------------------------------
paperless_url = os.getenv("PAPERLESS_URL", "http://localhost:8000")
embed_db = os.getenv("EMBED_DB", "documents_db")

# "standard" uses the raw question for retrieval, "distill" runs an extra LLM
# call first to strip conversational filler down to keywords.
PIPELINE = os.getenv("PIPELINE", "standard").lower()

# Retrieval tuning. See retrieve_with_score_filter for what gap_threshold does.
RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "10"))
GAP_THRESHOLD = float(os.getenv("GAP_THRESHOLD", "0.12"))


# --- Models ----------------------------------------------------------------
# Chat and embeddings can live on different Ollama hosts, both defaulting to
# OLLAMA_URL. Splitting them matters because the embedding model must stay
# identical to the one that built the FAISS index - moving chat to a GPU box
# should not silently move query embedding with it.
ollama_url = os.getenv("OLLAMA_URL")
ollama_chat_url = os.getenv("OLLAMA_CHAT_URL", ollama_url)
ollama_embed_url = os.getenv("OLLAMA_EMBED_URL", ollama_url)

# Embeddings MUST match what the watcher used (Ollama bge-m3), regardless of
# which provider generates answers - it's what built the vector DB.
embeddings = OllamaEmbeddings(
    model=os.getenv("OLLAMA_EMBEDDING_MODEL"),
    base_url=ollama_embed_url,
)

provider = os.getenv("PROVIDER", "ollama").upper()
if provider == "OLLAMA":
    llm = ChatOllama(model=os.getenv("OLLAMA_CHAT_MODEL"), base_url=ollama_chat_url)
elif provider == "OPENAI":
    llm = ChatOpenAI(model=os.getenv("OPENAI_CHAT_MODEL"), api_key=os.getenv("OPENAI_API_KEY"))
else:
    raise ValueError(f"Unknown provider: {provider}")

# --- Vector store ----------------------------------------------------------
# The index is a file on disk that the watcher rewrites whenever it ingests a
# document. This is a long-running process, so holding the copy loaded at
# startup would make everything ingested afterwards invisible until a restart.
# Reload when the file's mtime changes - one stat() per query, versus a reload
# that takes as long as reading the whole index.
_index_path = Path(embed_db) / "index.faiss"
_db_lock = threading.Lock()
_index_mtime = None
vector_db = None


def _reload_vector_db():
    global vector_db, _index_mtime
    vector_db = FAISS.load_local(embed_db, embeddings, allow_dangerous_deserialization=True)
    _index_mtime = _index_path.stat().st_mtime
    return vector_db


def get_vector_db():
    """Return the index, reloading it first if the watcher has written a newer one."""
    global _index_mtime
    try:
        mtime = _index_path.stat().st_mtime
    except FileNotFoundError:
        return vector_db          # mid-write; keep serving the copy we have

    if mtime != _index_mtime:
        with _db_lock:
            # Re-check inside the lock: endpoints run in a threadpool, so
            # concurrent requests would otherwise each trigger their own reload.
            if mtime != _index_mtime:
                _reload_vector_db()
                print(f"[core] reloaded index ({vector_db.index.ntotal} vectors)")
    return vector_db


if not _index_path.is_file():
    raise FileNotFoundError(
        f"Vector DB not found at {embed_db}/index.faiss. Run watcher.py first to build it."
    )
_reload_vector_db()


# --- Prompts ---------------------------------------------------------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "Your name is HomeDoc. You are a helpful assistant that answers questions about the user's personal home documents (statements, forms, receipts, manuals, etc). Answer ONLY using the provided context. Be friendly and polite. Do not greet the user. Do not start your answer with phrases like 'Based on the provided context' or 'According to the context' — answer directly. Cite the document title where the answer was found. If the answer cannot be found in the context, say: \"I am unable to answer that question\". Finish the answer by suggesting 2 to 3 follow up questions based on the content. Format the follow-up questions as a numbered list (e.g., 1. Question one? 2. Question two?).\n\nIMPORTANT: At the very end of your response, on a new line, write [SOURCE: exact document title] for the document you used to answer the question. Only cite one source. If you cannot answer, do not include a source."),
    ("system", "Chat History: {chat_history}"),
    ("human", "Context: {context}\n\nQuestion: {question}"),
])
chain = prompt | llm | StrOutputParser()

distill_prompt = ChatPromptTemplate.from_messages([
    ("system", "Extract only the key nouns and verbs from the user's question that are relevant for semantic document search. Remove conversational filler, question words, and pronouns. Return ONLY the keywords as a short phrase, nothing else."),
    ("human", "{question}"),
])
distill_chain = distill_prompt | llm | StrOutputParser()

title_prompt = ChatPromptTemplate.from_messages([
    ("system", "Based on the following user question and assistant answer, generate a concise title of 3 to 5 words that summarizes the topic. Return ONLY the title text, no quotes, no punctuation."),
    ("human", "User question: {question}\nAssistant answer: {answer}"),
])
title_chain = title_prompt | llm | StrOutputParser()


# --- Retrieval -------------------------------------------------------------
def retrieve_with_score_filter(query, k=None, gap_threshold=None):
    """Retrieve chunks, keeping only those before a sudden score gap (elbow method).

    Scores from the default FAISS index are L2 distances, so lower is better and
    the list arrives ascending. A large jump means we've fallen off the relevant
    set into noise. If the index is ever rebuilt with cosine/inner-product
    similarity this comparison inverts and must be flipped.
    """
    k = RETRIEVAL_K if k is None else k
    gap_threshold = GAP_THRESHOLD if gap_threshold is None else gap_threshold

    results = get_vector_db().similarity_search_with_score(query, k=k)
    if not results:
        return []

    filtered = [results[0][0]]  # always keep the top chunk
    for i in range(1, len(results)):
        if results[i][1] - results[i - 1][1] > gap_threshold:
            break
        filtered.append(results[i][0])
    return filtered


def build_context(chunks):
    """Flatten chunks into a prompt context string plus a title -> URL lookup."""
    context = ""
    title_to_url = {}
    seen_ids = set()
    for chunk in chunks:
        title = chunk.metadata.get("title", "?")
        paperless_id = chunk.metadata.get("paperless_id")
        context += f"[From {title}]\n{chunk.page_content}\n\n"
        if paperless_id and paperless_id not in seen_ids:
            title_to_url[title] = f"{paperless_url}/api/documents/{paperless_id}/preview/"
            seen_ids.add(paperless_id)
    return context, title_to_url


def format_history(messages):
    """Render LangChain messages (or {role, content} dicts) as a plain transcript."""
    out = ""
    for m in messages:
        if isinstance(m, HumanMessage):
            out += f"User: {m.content}\n"
        elif isinstance(m, AIMessage):
            out += f"Assistant: {m.content}\n"
        elif isinstance(m, dict):
            speaker = "User" if m.get("role") == "user" else "Assistant"
            out += f"{speaker}: {m.get('content', '')}\n"
    return out


# --- Response parsing ------------------------------------------------------
# Models differ in where they put the trailer: some give it its own line, others
# append it to the end of the final sentence. Two patterns cover both without
# reintroducing false positives:
#   - bracketed form, matched anywhere. The brackets make it unambiguous, so a
#     mid-sentence "the source of funds" cannot match.
#   - unbracketed form, anchored to a whole line, where there is nothing to
#     disambiguate it from ordinary prose.
_SOURCE_LINE = re.compile(
    r"\[[ \t]*SOURCE[ \t]*:[ \t]*([^\]\n]+?)[ \t]*\]"
    r"|^[ \t]*SOURCE[ \t]*:[ \t]*(.+?)[ \t]*$",
    re.IGNORECASE | re.MULTILINE,
)
# Used while streaming to find where the trailer begins so it never reaches the
# client. Must mirror _SOURCE_LINE's two placements: a bracketed trailer can be
# appended to the end of a sentence, so requiring a preceding newline here would
# let an inline trailer stream straight to the screen.
_SOURCE_CUT = re.compile(r"\[[ \t]*SOURCE[ \t]*:|\n[ \t]*SOURCE[ \t]*:", re.IGNORECASE)


def parse_sources(response, title_to_url):
    """Pull the cited title out of the [SOURCE: ...] trailer and map it to a URL."""
    # Two alternatives in the pattern, so each match yields one populated group.
    matches = [b or u for b, u in _SOURCE_LINE.findall(response) if (b or u).strip()]
    if not matches:
        return []

    cited = matches[-1].strip().lower()  # the trailer is the last such mention
    for t, u in title_to_url.items():  # exact match wins
        if t.lower() == cited:
            return [{"title": t, "url": u}]
    for t, u in title_to_url.items():  # then substring either direction
        if cited in t.lower() or t.lower() in cited:
            return [{"title": t, "url": u}]
    return []


def strip_source_line(response):
    """Remove the [SOURCE: ...] trailer from text shown to the user."""
    return _SOURCE_LINE.sub("", response).strip()


# Matches each numbered follow-up. Items may start a line or follow the previous
# question inline ("1. One? 2. Two?"), which is the format the prompt's own
# example demonstrates, so no leading delimiter is required - matching one would
# be consumed by findall and cause every other item to be skipped. Capturing to
# the next "?" rather than greedily to the line end keeps inline lists separate.
# Requiring whitespace after the dot is what distinguishes "1. Question?" from a
# decimal such as "1.5 million".
_FOLLOWUP = re.compile(r"(?<![\d.])[1-9]\.[ \t]+([A-Za-z0-9][^?\n]*\?)")


def parse_followups(answer):
    """Extract the suggested follow-ups from the '1. Question?' numbered list."""
    return [f.strip() for f in _FOLLOWUP.findall(answer)][:3]


def generate_chat_title(question, answer):
    try:
        title = title_chain.invoke({"question": question, "answer": answer}).strip()
        return title.replace('"', "").replace("\n", " ").strip()[:50]
    except Exception as e:
        print(f"[title_gen] Error: {e}")
        return question[:50]


# --- Answer generation -----------------------------------------------------
# How much of the tail to withhold while streaming. The trailer is only
# recognisable once "\n[SOURCE:" has fully arrived, so we lag far enough behind
# that a partially-formed marker is never emitted.
_HOLDBACK = 24


def _visible_text(full):
    """Return the user-facing text of a partial response, trailers removed.

    Trailers are excised in place rather than truncating everything after them:
    the prompt asks for the citation last, but models do not reliably comply,
    and some emit it before the follow-up list. Truncating would silently drop
    those follow-ups. A trailer that is still arriving withholds the remainder
    until it completes, so a half-formed marker never reaches the client.
    """
    out = []
    i = 0
    while True:
        m = _SOURCE_CUT.search(full, i)
        if not m:
            out.append(full[i:])
            break
        out.append(full[i:m.start()])
        if full[m.start()] == "[":
            close = full.find("]", m.end())
            if close == -1:
                break
            i = close + 1
        else:  # unbracketed form runs to the end of its line
            nl = full.find("\n", m.end())
            if nl == -1:
                break
            i = nl
    return "".join(out).lstrip()


def ask_stream(question, history=None):
    """Run the pipeline, yielding events as the answer is generated.

    Yields {"type": "meta", ...} once, then {"type": "token", "text": ...} for
    each visible fragment, then a final {"type": "done", ...} carrying the full
    answer, sources and follow-ups.
    """
    history = history or []
    t_start = time.perf_counter()

    retrieval_query = question
    distilled = None
    if PIPELINE == "distill":
        distilled = distill_chain.invoke({"question": question}).strip()
        retrieval_query = distilled

    chunks = retrieve_with_score_filter(retrieval_query)
    context, title_to_url = build_context(chunks)
    t_retrieved = time.perf_counter()

    yield {
        "type": "meta",
        "distilled": distilled,
        "chunks": len(chunks),
        "documents": list(title_to_url.keys()),
    }

    payload = {
        "context": context,
        "chat_history": format_history(history),
        "question": question,
    }

    full = ""    # everything the LLM has produced, including any trailer
    emitted = 0  # chars of the visible text already sent
    parts = []

    t_first = None
    for token in chain.stream(payload):
        full += token
        if t_first is None and token:
            t_first = time.perf_counter()

        visible = _visible_text(full)
        # Hold back a tail: a partially-arrived "[SOURCE:" is not yet
        # recognisable as a trailer, so withhold enough that it never escapes.
        limit = max(emitted, len(visible) - _HOLDBACK)
        if limit > emitted:
            chunk = visible[emitted:limit]
            parts.append(chunk)
            emitted = limit
            yield {"type": "token", "text": chunk}

    # Flush whatever the holdback withheld. Trailing whitespace can only fall in
    # this final chunk, so rstrip here trims the answer without desyncing it.
    tail = _visible_text(full)[emitted:].rstrip()
    if tail:
        parts.append(tail)
        yield {"type": "token", "text": tail}

    # Built from what was actually streamed, so a client concatenating deltas
    # ends up with exactly this string.
    answer = "".join(parts)

    t_end = time.perf_counter()
    yield {
        "type": "done",
        "answer": answer,
        "sources": parse_sources(full, title_to_url),
        "followups": parse_followups(answer),
        "distilled": distilled,
        # Retrieval is consistently sub-second, so a slow response is almost
        # always ttft - i.e. the model host, not this pipeline.
        "timing": {
            "retrieval": round(t_retrieved - t_start, 3),
            "ttft": round(t_first - t_retrieved, 3) if t_first else None,
            "generation": round(t_end - t_first, 3) if t_first else None,
            "total": round(t_end - t_start, 3),
        },
    }


def ask(question, history=None):
    """Blocking variant of ask_stream. Returns the final result dict."""
    result = {}
    for event in ask_stream(question, history):
        if event["type"] == "done":
            result = event
    return result


# --- Chat history persistence ----------------------------------------------
# Optional: OpenAI-compatible clients send their own history with each request
# and won't touch this. It exists for frontends that want server-side sessions.
chat_db_path = Path(embed_db) / "chat_history.db"


def init_chat_db():
    conn = sqlite3.connect(chat_db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            role TEXT,
            content TEXT,
            sources TEXT,
            followups TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(session_id) REFERENCES chat_sessions(id)
        )
    """)
    conn.commit()
    conn.close()


init_chat_db()


def create_session(title="New Chat"):
    conn = sqlite3.connect(chat_db_path)
    session_id = conn.execute("INSERT INTO chat_sessions (title) VALUES (?)", (title,)).lastrowid
    conn.commit()
    conn.close()
    return session_id


def save_message(session_id, role, content, sources=None, followups=None):
    conn = sqlite3.connect(chat_db_path)
    conn.execute(
        "INSERT INTO chat_messages (session_id, role, content, sources, followups) VALUES (?, ?, ?, ?, ?)",
        (session_id, role, content, json.dumps(sources), json.dumps(followups)),
    )
    conn.commit()
    conn.close()


def get_sessions():
    conn = sqlite3.connect(chat_db_path)
    rows = conn.execute(
        "SELECT id, title, created_at FROM chat_sessions ORDER BY created_at DESC"
    ).fetchall()
    conn.close()
    return [{"id": r[0], "title": r[1], "created_at": r[2]} for r in rows]


def get_messages(session_id):
    conn = sqlite3.connect(chat_db_path)
    rows = conn.execute(
        "SELECT role, content, sources, followups FROM chat_messages WHERE session_id = ? ORDER BY id ASC",
        (session_id,),
    ).fetchall()
    conn.close()

    messages = []
    for role, content, sources, followups in rows:
        msg = {"role": role, "content": content}
        try:
            msg["sources"] = json.loads(sources) if sources else None
            msg["followups"] = json.loads(followups) if followups else None
        except json.JSONDecodeError:
            msg["sources"] = None
            msg["followups"] = None
        messages.append(msg)
    return messages


def update_session_title(session_id, title):
    conn = sqlite3.connect(chat_db_path)
    conn.execute("UPDATE chat_sessions SET title = ? WHERE id = ?", (title, session_id))
    conn.commit()
    conn.close()


def delete_session(session_id):
    conn = sqlite3.connect(chat_db_path)
    conn.execute("DELETE FROM chat_messages WHERE session_id = ?", (session_id,))
    conn.execute("DELETE FROM chat_sessions WHERE id = ?", (session_id,))
    conn.commit()
    conn.close()
