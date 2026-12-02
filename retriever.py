# RAG Retriever: embed corpus chunks and retrieve most relevant documents using cosine similarity
# Run: .venv/bin/python src/retriever.py
import json
import os
import urllib.request
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHUNKS_PATH = os.path.join(BASE_DIR, "data", "corpus", "chunks.json")
INDEX_PATH = os.path.join(BASE_DIR, "data", "corpus", "embeddings.npy")


def get_embedding(text):
    """Call local Ollama nomic-embed-text to get 768-dim vector."""
    data = json.dumps({"model": "nomic-embed-text", "prompt": text}).encode("utf-8")
    req = urllib.request.Request(
        "http://localhost:11434/api/embeddings",
        data=data,
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req) as resp:
        res = json.loads(resp.read().decode("utf-8"))
        return res["embedding"]


def build_index():
    """Embed all chunks in data/corpus/chunks.json and save to embeddings.npy."""
    with open(CHUNKS_PATH, "r") as f:
        chunks = json.load(f)

    print(f"Embedding {len(chunks)} chunks with nomic-embed-text...")
    embeddings = []
    for i, c in enumerate(chunks):
        emb = get_embedding(c["text"])
        embeddings.append(emb)
        if (i + 1) % 15 == 0 or (i + 1) == len(chunks):
            print(f"  Processed {i + 1}/{len(chunks)} chunks")

    emb_arr = np.array(embeddings, dtype=np.float32)
    # Normalize rows so dot product equals cosine similarity
    norms = np.linalg.norm(emb_arr, axis=1, keepdims=True)
    emb_arr = emb_arr / np.maximum(norms, 1e-10)
    np.save(INDEX_PATH, emb_arr)
    print("Saved embedding index to", INDEX_PATH)


def load_retriever():
    """Load chunks and embedding matrix."""
    if not os.path.exists(INDEX_PATH):
        build_index()
    with open(CHUNKS_PATH, "r") as f:
        chunks = json.load(f)
    embeddings = np.load(INDEX_PATH)
    return chunks, embeddings


def retrieve(query, top_k=3):
    """Retrieve top-k chunks with highest cosine similarity to query."""
    chunks, embeddings = load_retriever()
    q_emb = np.array(get_embedding(query), dtype=np.float32)
    q_norm = np.linalg.norm(q_emb)
    if q_norm > 0:
        q_emb = q_emb / q_norm

    sims = np.dot(embeddings, q_emb)
    top_indices = np.argsort(sims)[::-1][:top_k]

    results = []
    for idx in top_indices:
        c = chunks[idx]
        results.append({
            "id": c["id"],
            "source": c["source"],
            "page": c["page"],
            "score": float(sims[idx]),
            "text": c["text"]
        })
    return results


if __name__ == "__main__":
    build_index()
    test_q = "High pressure compressor degradation and outlet temperature"
    print("\nTest Query:", test_q)
    hits = retrieve(test_q, top_k=2)
    for h in hits:
        print(f"[{h['id']}] score={h['score']:.3f} | {h['source']}")
        # pyrefly: ignore[bad-index]
        print(f"  {h['text'][:120]}...\n")


        #   FAA Handbook PDF
        #           |
        #           |
        #   Saxena 2008 PDF
        #           |
        #           v
        #     Text Extraction
        #           |
        #           v
        #      Text Chunking
        #           |
        #           v
        #      chunks.json
        #           |
        #           v
        #  Ollama Embedding Model
        #    (nomic-embed-text)
        #           |
        #           v
        #   Numerical Embeddings
        #           |
        #           v
        #    Normalization
        #           |
        #           v
        #    embeddings.npy
        #           |
        #           |
        #   USER ASKS QUESTION
        #           |
        #           v
        #   Generate Query Embedding
        #           |
        #           v
        #   Cosine Similarity
        #           |
        #           v
        #   Retrieve Top-K Chunks
        #           |
        #           v
        #      LLM (Ollama)
        #           |
        #           v
        #    Generate Answer