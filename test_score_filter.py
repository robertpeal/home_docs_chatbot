"""
Test the relative score drop (elbow method) for filtering chunks.
Usage:
    python test_score_filter.py "your question"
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
print(f"Loaded vector DB from {embed_db}/\n")


def filter_chunks_by_score(results, gap_threshold=0.12):
    """Keep chunks until there's a sudden jump in the L2 distance score."""
    if not results:
        return []
    
    filtered = [results[0]]  # Always keep the top chunk
    for i in range(1, len(results)):
        prev_score = results[i-1][1]
        curr_score = results[i][1]
        
        # If the score jumped up significantly, stop adding chunks
        if curr_score - prev_score > gap_threshold:
            break
        filtered.append(results[i])
        
    return filtered


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query", help="The question to search for")
    parser.add_argument("--k", type=int, default=10, help="Initial number of chunks to fetch (default 10)")
    parser.add_argument("--gap", type=float, default=0.12, help="Score gap threshold to trigger cutoff (default 0.12)")
    args = parser.parse_args()

    # Fetch more chunks than we normally would, so the filter has room to work
    results = vector_db.similarity_search_with_score(args.query, k=args.k)

    print(f"Query: '{args.query}'")
    print(f"Fetched {len(results)} chunks. Applying gap threshold of {args.gap}...")
    print("-" * 60)

    # Print all retrieved chunks with their scores
    print("\nALL RETRIEVED CHUNKS (sorted by score, lowest/best first):")
    for i, (chunk, score) in enumerate(results):
        title = chunk.metadata.get("title", "?")[:40]
        print(f"  {i+1}. [Score: {score:.4f}] {title}")

    # Apply the filter
    filtered = filter_chunks_by_score(results, gap_threshold=args.gap)

    print("\n" + "=" * 60)
    print(f"CHUNKS KEPT BY FILTER ({len(filtered)} of {len(results)}):")
    print("=" * 60)
    for i, (chunk, score) in enumerate(filtered):
        title = chunk.metadata.get("title", "?")[:40]
        content_preview = chunk.page_content[:150].replace("\n", " ")
        print(f"\n--- Kept Chunk {i+1} ---")
        print(f"Score: {score:.4f}")
        print(f"Title: {title}")
        print(f"Preview: {content_preview}...")
    
    print("\n" + "-" * 60)
    print("Done.")