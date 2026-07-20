"""
Test the retriever directly without hitting the LLM.
Usage:
    python test_retriever.py "your question here"
    python test_retriever.py "your question" --k 3
    python test_retriever.py "your question" --k 5 --mmr
"""
import argparse
import os
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings
from dotenv import load_dotenv
load_dotenv()

# Load embeddings (must match what the watcher used)
embeddings = OllamaEmbeddings(
    model=os.getenv("OLLAMA_EMBEDDING_MODEL"),
    base_url=os.getenv("OLLAMA_URL"),
)
embed_db = os.getenv("EMBED_DB", "documents_db")

# Load the vector DB
if not Path(embed_db + "/index.faiss").is_file():
    raise FileNotFoundError(f"Vector DB not found at {embed_db}/. Run watcher.py first.")
vector_db = FAISS.load_local(embed_db, embeddings, allow_dangerous_deserialization=True)
print(f"Loaded vector DB from {embed_db}/")
print()


def run_query(query, k=5, use_mmr=False):
    """Run a query against the retriever and print the results with scores."""
    print(f"Query: {query!r}")

    if use_mmr:
        # MMR doesn't expose scores easily via similarity_search_with_score,
        # so we use the retriever interface for MMR.
        search_kwargs = {"k": k, "fetch_k": max(k * 4, 20)}
        retriever = vector_db.as_retriever(search_type="mmr", search_kwargs=search_kwargs)
        chunks = retriever.invoke(query)
        print(f"Search type: mmr, k={k}, fetch_k={search_kwargs['fetch_k']}")
        print(f"(MMR doesn't expose raw scores - showing chunks only)")
        print("=" * 80)
        for i, chunk in enumerate(chunks):
            title = chunk.metadata.get("title", "?")
            paperless_id = chunk.metadata.get("paperless_id", "?")
            content_preview = chunk.page_content[:300].replace("\n", " ")
            print(f"\n--- Chunk {i + 1} of {len(chunks)} ---")
            print(f"Title:        {title}")
            print(f"Paperless ID: {paperless_id}")
            print(f"Content chars: {len(chunk.page_content)}")
            print(f"Preview:      {content_preview}...")
    else:
        # Use similarity_search_with_score to get L2 distances
        results = vector_db.similarity_search_with_score(query, k=k)
        print(f"Search type: similarity, k={k}")
        print(f"(Scores are L2 distance - LOWER = more relevant)")
        print("=" * 80)
        for i, (chunk, score) in enumerate(results):
            title = chunk.metadata.get("title", "?")
            paperless_id = chunk.metadata.get("paperless_id", "?")
            content_preview = chunk.page_content[:300].replace("\n", " ")
            print(f"\n--- Chunk {i + 1} of {len(results)} ---")
            print(f"Score (L2):   {score:.4f}")
            print(f"Title:        {title}")
            print(f"Paperless ID: {paperless_id}")
            print(f"Content chars: {len(chunk.page_content)}")
            print(f"Preview:      {content_preview}...")

    print("\n" + "=" * 80)
    print("Done. (No LLM was called.)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test the retriever without the LLM")
    parser.add_argument("query", help="The question to search for")
    parser.add_argument("--k", type=int, default=5, help="Number of chunks to retrieve (default: 5)")
    parser.add_argument("--mmr", action="store_true", help="Use MMR search (diversifies results)")
    args = parser.parse_args()

    run_query(args.query, k=args.k, use_mmr=args.mmr)