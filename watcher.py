# %%
import glob
import sqlite3
import hashlib
import time
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
import os
from dotenv import load_dotenv
load_dotenv()


# %%
watch_folder = os.getenv("WATCH_FOLDER")
embed_db = os.getenv("EMBED_DB")
poll_interval = os.getenv("POLL_INTERVAL")

# %%
#Create database function
def init_file_db(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(
        """CREATE TABLE IF NOT EXISTS files (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path         TEXT UNIQUE,
            file_hash         TEXT,
            status            TEXT DEFAULT 'pending',
            chunk_count       INTEGER,
            error_message     TEXT,
            first_seen_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_processed_at TIMESTAMP
            )
        """)
    conn.commit()
    conn.close()

#Call Create Database function
file_db_path = Path(embed_db) / "files.db"
Path(embed_db).mkdir(parents=True, exist_ok=True)   # make sure the folder exists
init_file_db(file_db_path)


# %%
# Hash a file's contents (sha256) - reads in 8KB chunks so big PDFs don't blow up memory
def hash_file(file_path):
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()


# Scan the watch folder, upsert each file into the DB, return list of pending files
def scan_folder(watch_folder, db_path):
    files = glob.glob(os.path.join(watch_folder, "*.pdf"))

    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()

        for file_path in files:
            file_hash = hash_file(file_path)
            cursor.execute(
                """INSERT INTO files (file_path, file_hash)
                   VALUES (?, ?)
                   ON CONFLICT(file_path) DO UPDATE SET
                       file_hash = excluded.file_hash,
                       status = CASE
                           WHEN files.file_hash = excluded.file_hash THEN files.status
                           ELSE 'pending'
                       END
                """,
                (file_path, file_hash),
            )

        conn.commit()

        cursor.execute("SELECT id, file_path FROM files WHERE status = 'pending'")
        pending_files = cursor.fetchall()

    return pending_files


# %%
# Embeddings setup (uses Ollama by default - swap for OpenAIEmbeddings if needed)
embeddings = OllamaEmbeddings(
    model=os.getenv("OLLAMA_EMBEDDING_MODEL"),
    base_url=os.getenv("OLLAMA_URL"),
)

# Text splitter - shared between all processing calls
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)


# %%
# Load the FAISS vector DB from disk, or return None if it doesn't exist yet.
# The DB will be created on the first call to process_pending() when there are
# chunks to embed (FAISS can't be created empty in a useful way).
def load_vector_db(embed_db, embeddings):
    index_path = Path(embed_db) / "index.faiss"
    if index_path.is_file():
        vector_db = FAISS.load_local(
            embed_db,
            embeddings,
            allow_dangerous_deserialization=True,
        )
        print("Vector DB loaded from disk")
        return vector_db
    print("No existing vector DB found - will create on first file processed")
    return None


# %%
# Process each pending file: load PDF, chunk, embed, add to vector DB, mark completed.
# If vector_db is None (first run), create it from the first file's chunks.
def process_pending(pending_files, vector_db, db_path, embeddings, embed_db):
    if not pending_files:
        print("No pending files to process.")
        return vector_db

    for file_id, file_path in pending_files:
        print(f"Processing [{file_id}] {file_path} ...")
        try:
            # Mark as processing (so a crash leaves a clear state)
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    "UPDATE files SET status = 'processing' WHERE id = ?",
                    (file_id,),
                )
                conn.commit()

            # Load the PDF and split into chunks
            loader = PyPDFLoader(file_path)
            pages = loader.load()
            chunks = splitter.split_documents(pages)
            print(f"  -> {len(chunks)} chunks")

            # Add chunks to the vector DB (create it if this is the first file)
            if vector_db is None:
                vector_db = FAISS.from_documents(chunks, embeddings)
                print("  -> created new vector DB")
            else:
                vector_db.add_documents(chunks)

            # Persist the vector DB to disk after each file (crash safety)
            vector_db.save_local(embed_db)

            # Mark as completed
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    """UPDATE files
                       SET status = 'completed',
                           chunk_count = ?,
                           last_processed_at = CURRENT_TIMESTAMP
                       WHERE id = ?""",
                    (len(chunks), file_id),
                )
                conn.commit()

            print(f"  -> completed ({len(chunks)} chunks indexed)")

        except Exception as e:
            # Something went wrong - record the error and move on
            print(f"  -> FAILED: {e}")
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    """UPDATE files
                       SET status = 'failed',
                           error_message = ?
                       WHERE id = ?""",
                    (str(e)[:500], file_id),
                )
                conn.commit()

    return vector_db


# %%
# --- Main entry point ---
if __name__ == "__main__":
    # Initial setup
    init_file_db(file_db_path)
    vector_db = load_vector_db(embed_db, embeddings)

    # First scan + process (index anything already in the folder)
    print("\n=== Initial scan ===")
    pending = scan_folder(watch_folder, file_db_path)
    print(f"Found {len(pending)} pending file(s):")
    for file_id, file_path in pending:
        print(f"  [{file_id}] {file_path}")
    vector_db = process_pending(
        pending, vector_db, file_db_path, embeddings, embed_db
    )

    # Watch loop - poll every poll_interval seconds for new files
    poll_seconds = int(poll_interval) if poll_interval else 600
    print(f"\n=== Watching (polling every {poll_seconds}s). Press Ctrl+C to stop. ===")

    try:
        while True:
            time.sleep(poll_seconds)
            pending = scan_folder(watch_folder, file_db_path)
            if pending:
                print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] New pending files:")
                for file_id, file_path in pending:
                    print(f"  [{file_id}] {file_path}")
                vector_db = process_pending(
                    pending, vector_db, file_db_path, embeddings, embed_db
                )
            else:
                print(f"[{time.strftime('%H:%M:%S')}] No new files.")
    except KeyboardInterrupt:
        print("\nShutting down. Bye!")