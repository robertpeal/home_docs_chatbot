# %%
import sqlite3
import time
from pathlib import Path
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document
import os
from dotenv import load_dotenv
load_dotenv()


# %%
# Config
embed_db = os.getenv("EMBED_DB", "documents_db")
poll_interval = int(os.getenv("POLL_INTERVAL", "600"))
paperless_url = os.getenv("PAPERLESS_URL", "http://localhost:8000")
paperless_token = os.getenv("PAPERLESS_API_TOKEN", "")

# Pin the API version rather than riding the server's default. Paperless serves
# its newest version when no Accept header is sent, so an upgrade could silently
# change response shapes underneath us. v3.0 dropped everything below v9; v10 is
# current. Bump deliberately after checking the API changelog.
PAPERLESS_API_VERSION = os.getenv("PAPERLESS_API_VERSION", "10")


# API helper
def api_get(path, params=None):
    """Make an authenticated GET request to the paperless API."""
    url = f"{paperless_url}/api{path}"
    headers = {
        "Authorization": f"Token {paperless_token}",
        "Accept": f"application/json; version={PAPERLESS_API_VERSION}",
    }
    r = requests.get(url, headers=headers, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


# %%
# SQLite setup - tracks which documents we've indexed, by paperless doc ID.
def init_file_db(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """CREATE TABLE IF NOT EXISTS documents (
            id                INTEGER PRIMARY KEY,
            paperless_id      INTEGER UNIQUE,
            title             TEXT,
            content_hash      TEXT,
            status            TEXT DEFAULT 'pending',
            chunk_count       INTEGER,
            error_message     TEXT,
            first_seen_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_processed_at TIMESTAMP,
            modified_at       TEXT
        )
        """
    )
    conn.commit()
    conn.close()


file_db_path = Path(embed_db) / "files.db"
Path(embed_db).mkdir(parents=True, exist_ok=True)
init_file_db(file_db_path)


# %%
# Embeddings setup - must match what the chatbots use.
embeddings = OllamaEmbeddings(
    model=os.getenv("OLLAMA_EMBEDDING_MODEL"),
    base_url=os.getenv("OLLAMA_URL"),
)

# Text splitter - large chunks so short docs fit in 1 chunk entirely, while long
# docs (e.g. 100-page manuals) are split into a few large sections.
#
# The ceiling is Ollama's embedding batch size, NOT bge-m3's context window.
# Raising num_ctx does not move it. Anything past the cap is silently dropped:
# the text still reaches the LLM if its chunk is retrieved, but never influenced
# the vector, so the chunk cannot be found by anything only in its tail.
#
# The cap is per-host (measured: 2,048 tokens on one instance, 4,096 on another)
# and chars-per-token varies 2.4-8.5x across real documents - OCR'd statements
# full of account numbers are far denser than prose. Run check_embed_limit.py
# against the host that does the embedding and size accordingly.
#
# 8000 chars at the densest observed ratio (2.36) is ~3,390 tokens, inside a
# 4,096-token cap with headroom.
chunk_size = int(os.getenv("CHUNK_SIZE", "8000"))
chunk_overlap = int(os.getenv("CHUNK_OVERLAP", "800"))
splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


# %%
def load_vector_db(embed_db, embeddings):
    """Load the FAISS vector DB from disk, or return None if it doesn't exist yet."""
    index_path = Path(embed_db) / "index.faiss"
    if index_path.is_file():
        vector_db = FAISS.load_local(
            embed_db,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        print("Vector DB loaded from disk")
        return vector_db
    print("No existing vector DB found - will create on first document processed")
    return None


# %%
def fetch_all_documents():
    """Fetch all documents from paperless, paginating if needed.
    Returns a list of doc dicts with at least: id, title, content, modified, archived_file_name."""
    docs = []
    url_path = "/documents/"
    params = {"page_size": 100}
    while url_path:
        data = api_get(url_path, params=params if url_path == "/documents/" else None)
        docs.extend(data["results"])
        # Follow pagination - 'next' is a full URL, so we need to extract the path
        next_url = data.get("next")
        if next_url:
            # Convert full URL back to /api/... path
            from urllib.parse import urlparse, parse_qs
            parsed = urlparse(next_url)
            url_path = parsed.path.replace("/api", "") + (f"?{parsed.query}" if parsed.query else "")
            params = None  # params are now in the URL
        else:
            url_path = None
    return docs


def scan_documents(db_path):
    """Fetch all docs from paperless API, upsert into SQLite, return list of (db_id, paperless_id) that need processing."""
    api_docs = fetch_all_documents()
    print(f"Fetched {len(api_docs)} documents from paperless API")

    pending = []
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        for doc in api_docs:
            paperless_id = doc["id"]
            title = doc.get("title", "")
            modified = doc.get("modified", "")
            content = doc.get("content", "")

            # Use content length + modified timestamp as a cheap "content_hash"
            # (avoids hashing the full content every scan; modified timestamp
            # changes whenever paperless re-OCRs or edits the doc)
            content_hash = f"{len(content)}:{modified}"

            # Upsert - if new or content_hash changed, mark as pending
            cursor.execute(
                """INSERT INTO documents (paperless_id, title, content_hash, status, modified_at)
                   VALUES (?, ?, ?, 'pending', ?)
                   ON CONFLICT(paperless_id) DO UPDATE SET
                       title = excluded.title,
                       modified_at = excluded.modified_at,
                       content_hash = CASE
                           WHEN documents.content_hash = excluded.content_hash THEN documents.content_hash
                           ELSE excluded.content_hash
                       END,
                       status = CASE
                           WHEN documents.content_hash = excluded.content_hash THEN documents.status
                           ELSE 'pending'
                       END
                """,
                (paperless_id, title, content_hash, modified),
            )

        conn.commit()

        # Return all pending docs (with their content) so we can process them
        cursor.execute(
            """SELECT d.id, d.paperless_id FROM documents d
               WHERE d.status = 'pending' ORDER BY d.id"""
        )
        pending_rows = cursor.fetchall()

    # We need the content too - fetch it from the API docs we already have
    pending_with_content = []
    api_docs_by_id = {d["id"]: d for d in api_docs}
    for db_id, paperless_id in pending_rows:
        doc = api_docs_by_id.get(paperless_id)
        if doc:
            pending_with_content.append((db_id, paperless_id, doc))

    return pending_with_content


# %%
def process_pending(pending_docs, vector_db, db_path, embeddings, embed_db):
    """Process each pending doc: chunk its content, embed, add to vector DB, mark completed."""
    if not pending_docs:
        print("No pending documents to process.")
        return vector_db

    for db_id, paperless_id, doc in pending_docs:
        title = doc.get("title", f"doc_{paperless_id}")
        content = doc.get("content", "")
        print(f"Processing [{db_id}] paperless_id={paperless_id} - {title}")

        try:
            # Mark as processing
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    "UPDATE documents SET status = 'processing' WHERE id = ?",
                    (db_id,),
                )
                conn.commit()

            # Skip docs with no content (artwork, blank pages, etc.)
            if not content.strip():
                print(f"  -> no content, skipping (marking completed with 0 chunks)")
                with sqlite3.connect(db_path) as conn:
                    conn.execute(
                        """UPDATE documents
                           SET status = 'completed',
                               chunk_count = 0,
                               last_processed_at = CURRENT_TIMESTAMP
                           WHERE id = ?""",
                        (db_id,),
                    )
                    conn.commit()
                continue

            # Create a LangChain Document with metadata linking back to paperless
            chunk_doc = Document(
                page_content=content,
                metadata={
                    "paperless_id": paperless_id,
                    "title": title,
                    "source": doc.get("archived_file_name", ""),
                    "created": doc.get("created", ""),
                    "correspondent_id": doc.get("correspondent"),
                    "document_type_id": doc.get("document_type"),
                    "tag_ids": doc.get("tags", []),
                },
            )

            # Split into chunks - the metadata propagates to each chunk
            chunks = splitter.split_documents([chunk_doc])
            print(f"  -> {len(chunks)} chunks")

            # Add to vector DB (create it if this is the first doc)
            if vector_db is None:
                vector_db = FAISS.from_documents(chunks, embeddings)
                print("  -> created new vector DB")
            else:
                vector_db.add_documents(chunks)

            # Persist to disk after each doc (crash safety)
            vector_db.save_local(embed_db)

            # Mark as completed
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    """UPDATE documents
                       SET status = 'completed',
                           chunk_count = ?,
                           last_processed_at = CURRENT_TIMESTAMP
                       WHERE id = ?""",
                    (len(chunks), db_id),
                )
                conn.commit()

            print(f"  -> completed ({len(chunks)} chunks indexed)")

        except Exception as e:
            print(f"  -> FAILED: {e}")
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    """UPDATE documents
                       SET status = 'failed',
                           error_message = ?
                       WHERE id = ?""",
                    (str(e)[:500], db_id),
                )
                conn.commit()

    return vector_db


# %%
# --- Main entry point ---
if __name__ == "__main__":
    print("=== Home Documents Watcher (Paperless API mode) ===")
    print(f"Paperless URL: {paperless_url}")
    print(f"Embed DB: {embed_db}")
    print(f"Poll interval: {poll_interval}s")
    print()

    # Initial setup
    init_file_db(file_db_path)
    vector_db = load_vector_db(embed_db, embeddings)

    # First scan + process (index anything new from paperless)
    print("\n=== Initial scan ===")
    pending = scan_documents(file_db_path)
    print(f"Found {len(pending)} pending document(s)")
    vector_db = process_pending(
        pending, vector_db, file_db_path, embeddings, embed_db
    )

    # Watch loop - poll paperless API every poll_interval seconds
    print(f"\n=== Watching (polling every {poll_interval}s). Press Ctrl+C to stop. ===")

    try:
        while True:
            time.sleep(poll_interval)
            print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] Scanning...")
            pending = scan_documents(file_db_path)
            if pending:
                print(f"Found {len(pending)} pending document(s):")
                for db_id, paperless_id, doc in pending:
                    print(f"  [db={db_id}] paperless_id={paperless_id} - {doc.get('title', '?')}")
                vector_db = process_pending(
                    pending, vector_db, file_db_path, embeddings, embed_db
                )
            else:
                print("No new documents.")
    except KeyboardInterrupt:
        print("\nShutting down. Bye!")
