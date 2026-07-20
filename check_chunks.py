"""
Check how many chunks a specific document has in the vector DB.
Usage:
    python check_chunks.py <paperless_id>
"""
import argparse
import os
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv
load_dotenv()

embeddings = OllamaEmbeddings(
    model=os.getenv("OLLAMA_EMBEDDING_MODEL"),
    base_url=os.getenv("OLLAMA_URL"),
)
embed_db = os.getenv("EMBED_DB", "documents_db")

if not Path(embed_db + "/index.faiss").is_file():
    raise FileNotFoundError(f"Vector DB not found at {embed_db}/. Run watcher.py first.")
vector_db = FAISS.load_local(embed_db, embeddings, allow_dangerous_deserialization=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paperless_id", type=int, help="The Paperless document ID to check")
    args = parser.parse_args()

    # LangChain FAISS supports filtering by metadata
    # We use a dummy query because similarity_search requires one, but we just want the filter to work
    # Note: This might not be perfectly supported in all langchain versions, so we fall back to docstore iteration
    
    try:
        # Try the filter approach first
        results = vector_db.similarity_search(
            "dummy", 
            k=100, 
            filter={"paperless_id": args.paperless_id}
        )
        count = len(results)
    except Exception as e:
        print(f"Filter search failed ({e}), falling back to manual docstore iteration...")
        # Fallback: iterate the internal docstore directly
        count = 0
        results = []
        # The internal structure is vector_db.docstore._dict
        for doc_id, doc in vector_db.docstore._dict.items():
            if doc.metadata.get("paperless_id") == args.paperless_id:
                count += 1
                results.append(doc)

    print(f"\nDocument ID {args.paperless_id} has {count} chunk(s) in the vector DB.")
    if count > 0:
        print("Chunks:")
        for i, chunk in enumerate(results):
            print(f"  Chunk {i+1}: {len(chunk.page_content)} chars - '{chunk.metadata.get('title', '?')}'")