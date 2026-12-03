"""Advanced local RAG retrieval for the mixed aviation/NASA corpus.

Pipeline: domain query expansion -> dense cosine + BM25 -> weighted RRF -> MMR.
All models run locally through Ollama; no external API or new dependency is used.
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
CHUNKS_PATH = CORPUS_DIR / "chunks.json"
INDEX_PATH = CORPUS_DIR / "embeddings.npy"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

RRF_K = 60
CANDIDATE_MULTIPLIER = 8
MIN_CANDIDATES = 40
MMR_LAMBDA = 0.75
BM25_K1 = 1.5
BM25_B = 0.75

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "with",
}

# Conservative, bidirectional aviation abbreviations. Expansion improves lexical
# recall without invoking an LLM or adding unsupported terms to generated reports.
TERM_GROUPS = (
    ("hpc", "high pressure compressor"),
    ("lpc", "low pressure compressor"),
    ("hpt", "high pressure turbine"),
    ("lpt", "low pressure turbine"),
    ("t30", "hpc outlet temperature"),
    ("t50", "lpt outlet temperature"),
    ("ps30", "hpc outlet static pressure"),
    ("rul", "remaining useful life"),
    ("phm", "prognostics health management"),
    ("ndi", "nondestructive inspection"),
    ("ndt", "nondestructive testing"),
    ("borescope", "borescope inspection"),
)
EXPANSIONS: dict[str, set[str]] = {}
for group in TERM_GROUPS:
    for term in group:
        EXPANSIONS[term] = set(group) - {term}


def tokenize(text: str) -> list[str]:
    return [
        token for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in STOPWORDS
    ]


def expand_query(query: str) -> str:
    """Append known domain equivalents while preserving the original query."""
    lowered = query.lower()
    additions: set[str] = set()
    for term, equivalents in EXPANSIONS.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", lowered):
            additions.update(equivalents)
    return query if not additions else f"{query} {' '.join(sorted(additions))}"


def classify_query(query: str) -> str:
    """Select fusion weights appropriate for procedures vs. conceptual questions."""
    lowered = query.lower()
    if any(term in lowered for term in (
        "inspect", "repair", "replace", "overhaul", "torque", "install",
        "remove", "procedure", "borescope", "maintenance action",
    )):
        return "procedure"
    if any(term in lowered for term in (
        "rul", "remaining useful life", "degradation", "prognos", "predict",
        "data fusion", "deep learning", "health management",
    )):
        return "prognostics"
    return "general"


def ollama_embed(inputs: str | list[str]) -> list[list[float]]:
    """Embed one or more inputs with nomic's asymmetric retrieval prefixes."""
    payload = json.dumps({"model": EMBED_MODEL, "input": inputs}).encode("utf-8")
    request = urllib.request.Request(
        f"{OLLAMA_URL}/api/embed",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    if "embeddings" not in result:
        raise RuntimeError(f"Ollama embedding failed: {result.get('error', result)}")
    return result["embeddings"]


def get_embedding(text: str) -> list[float]:
    """Backward-compatible single-query embedding helper."""
    return ollama_embed(f"search_query: {text}")[0]


def build_index(batch_size: int = 24) -> np.ndarray:
    """Build normalized document embeddings using batched Ollama requests."""
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(
            f"{CHUNKS_PATH} is missing. Run `python build_corpus.py` first."
        )
    chunks = json.loads(CHUNKS_PATH.read_text())
    print(f"Embedding {len(chunks)} advanced chunks with {EMBED_MODEL}...")
    batches: list[np.ndarray] = []
    for start in range(0, len(chunks), batch_size):
        texts = [
            f"search_document: {chunk['text']}"
            for chunk in chunks[start:start + batch_size]
        ]
        batch = np.asarray(ollama_embed(texts), dtype=np.float32)
        batches.append(batch)
        done = min(start + batch_size, len(chunks))
        print(f"  Embedded {done}/{len(chunks)} chunks", flush=True)

    embeddings = np.vstack(batches)
    if embeddings.shape != (len(chunks), 768):
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings /= np.maximum(norms, 1e-10)
    temporary_path = INDEX_PATH.with_suffix(".tmp.npy")
    np.save(temporary_path, embeddings)
    temporary_path.replace(INDEX_PATH)
    print(f"Saved {embeddings.shape} embedding index to {INDEX_PATH}")
    load_index.cache_clear()
    return embeddings


class BM25:
    """Okapi BM25 lexical index, suited to exact part/sensor/procedure terms."""

    def __init__(self, documents: list[list[str]]):
        self.term_frequencies = [Counter(document) for document in documents]
        self.lengths = np.asarray([len(document) for document in documents], dtype=float)
        self.average_length = max(float(self.lengths.mean()), 1.0)
        document_count = len(documents)
        frequencies: Counter[str] = Counter()
        for document in documents:
            frequencies.update(set(document))
        self.idf = {
            term: math.log(1 + (document_count - count + 0.5) / (count + 0.5))
            for term, count in frequencies.items()
        }

    def scores(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.term_frequencies), dtype=np.float32)
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for index, frequencies in enumerate(self.term_frequencies):
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + BM25_K1 * (
                    1 - BM25_B + BM25_B * self.lengths[index] / self.average_length
                )
                scores[index] += idf * frequency * (BM25_K1 + 1) / denominator
        return scores


class AdvancedRetriever:
    def __init__(self, chunks: list[dict], embeddings: np.ndarray):
        if len(chunks) != len(embeddings):
            raise ValueError("Chunk and embedding counts differ; rebuild the index")
        self.chunks = chunks
        self.embeddings = embeddings
        self.bm25 = BM25([tokenize(chunk["text"]) for chunk in chunks])

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        *,
        doc_types: list[str] | None = None,
        topics: list[str] | None = None,
        sources: list[str] | None = None,
        diversify: bool = True,
        strategy: str = "hybrid",
    ) -> list[dict]:
        """Return ranked evidence chunks with controllable retrieval strategy.

        Strategies:
        - "hybrid": dense + BM25 fused by RRF then MMR re-ranking (default).
        - "dense":  dense-only cosine ranking, no lexical, MMR diversify disabled.
        - "bm25":   BM25-only lexical ranking, no dense, MMR diversify disabled.
        """
        if not query.strip():
            raise ValueError("Query must not be empty")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if strategy not in {"hybrid", "dense", "bm25"}:
            raise ValueError(f"Unknown strategy '{strategy}'; choose from hybrid/dense/bm25")

        allowed = np.ones(len(self.chunks), dtype=bool)
        if doc_types:
            allowed &= np.asarray([
                chunk.get("doc_type") in doc_types for chunk in self.chunks
            ])
        if topics:
            required_topics = set(topics)
            allowed &= np.asarray([
                bool(required_topics & set(chunk.get("topics", [])))
                for chunk in self.chunks
            ])
        if sources:
            allowed &= np.asarray([
                chunk["source"] in sources for chunk in self.chunks
            ])
        eligible = np.flatnonzero(allowed)
        if not len(eligible):
            return []

        expanded = expand_query(query)

        if strategy in {"dense", "hybrid"}:
            query_embedding = np.asarray(
                ollama_embed(f"search_query: {expanded}")[0], dtype=np.float32
            )
            query_embedding /= max(float(np.linalg.norm(query_embedding)), 1e-10)
            dense = self.embeddings @ query_embedding
            if strategy == "dense":
                selected = eligible[np.argsort(dense[eligible])[::-1][:top_k]].tolist()
                return self._format_results(selected, query, dense=dense)
        else:
            dense = None

        lexical = self.bm25.scores(expanded)
        if strategy == "bm25":
            selected = eligible[np.argsort(lexical[eligible])[::-1][:top_k]].tolist()
            return self._format_results(selected, query, lexical=lexical)

        assert dense is not None  # hybrid always computes dense scores above
        # Weighted Reciprocal Rank Fusion: procedure queries benefit more from
        # exact lexical terms; conceptual prognostics queries favor semantics.
        candidate_count = min(
            max(CANDIDATE_MULTIPLIER * top_k, MIN_CANDIDATES), len(eligible)
        )
        eligible_dense = eligible[np.argsort(dense[eligible])[::-1][:candidate_count]]
        eligible_lexical = eligible[np.argsort(lexical[eligible])[::-1][:candidate_count]]
        intent = classify_query(query)
        dense_weight, lexical_weight = {
            "procedure": (1.0, 1.25),
            "prognostics": (1.25, 1.0),
            "general": (1.0, 1.0),
        }[intent]

        fused: dict[int, float] = {}
        for rank, index in enumerate(eligible_dense):
            fused[int(index)] = fused.get(int(index), 0.0) + dense_weight / (RRF_K + rank + 1)
        for rank, index in enumerate(eligible_lexical):
            # Exclude zero-BM25 padding from the lexical ranked list.
            if lexical[index] > 0:
                fused[int(index)] = fused.get(int(index), 0.0) + lexical_weight / (RRF_K + rank + 1)

        candidates = sorted(fused, key=lambda index: fused[index], reverse=True)
        if diversify and len(candidates) > top_k:
            selected = self._mmr(candidates, fused, dense, top_k)
        else:
            selected = candidates[:top_k]
        return self._format_results(selected, query, dense=dense, lexical=lexical, fused=fused)

    def _format_results(
        self,
        selected: list[int],
        query: str,
        *,
        dense: np.ndarray | None = None,
        lexical: np.ndarray | None = None,
        fused: dict[int, float] | None = None,
    ) -> list[dict]:
        """Format results into the standard dict schema used by CAEMR."""
        results = []
        for index in selected:
            chunk = self.chunks[index]
            results.append({
                "id": chunk["id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "section": chunk.get("section", ""),
                "doc_type": chunk.get("doc_type", "unknown"),
                "topics": chunk.get("topics", []),
                "score": float(dense[index]) if dense is not None else 0.0,
                "dense_score": float(dense[index]) if dense is not None else 0.0,
                "bm25_score": float(lexical[index]) if lexical is not None else 0.0,
                "rrf_score": float(fused[index]) if fused is not None else 0.0,
                "query_intent": classify_query(query),
                "text": chunk["text"],
            })
        return results

    def _mmr(
        self,
        candidates: list[int],
        fused: dict[int, float],
        dense: np.ndarray,
        top_k: int,
    ) -> list[int]:
        """Maximal Marginal Relevance removes near-duplicate adjacent chunks."""
        maximum = max(fused.values()) or 1.0
        relevance = {index: fused[index] / maximum for index in candidates}
        selected = [candidates[0]]
        pool = candidates[1:]
        while pool and len(selected) < top_k:
            def marginal_relevance(index: int) -> float:
                redundancy = max(
                    max(0.0, float(self.embeddings[index] @ self.embeddings[other]))
                    for other in selected
                )
                # A small dense-score tiebreaker favors semantically strong text.
                return (
                    MMR_LAMBDA * relevance[index]
                    + 0.05 * max(0.0, float(dense[index]))
                    - (1 - MMR_LAMBDA) * redundancy
                )

            best = max(pool, key=marginal_relevance)
            selected.append(best)
            pool.remove(best)
        return selected


@lru_cache(maxsize=1)
def load_index() -> AdvancedRetriever:
    if not CHUNKS_PATH.exists() or not INDEX_PATH.exists():
        if not CHUNKS_PATH.exists():
            import build_corpus
            build_corpus.build_advanced_corpus()
        build_index()
    chunks = json.loads(CHUNKS_PATH.read_text())
    embeddings = np.load(INDEX_PATH)
    if len(chunks) != len(embeddings):
        build_index()
        embeddings = np.load(INDEX_PATH)
    return AdvancedRetriever(chunks, embeddings)


def retrieve(query: str, top_k: int = 3, **kwargs) -> list[dict]:
    """Public API used by CAEMR and the Streamlit application."""
    return load_index().retrieve(query, top_k=top_k, **kwargs)


if __name__ == "__main__":
    build_index()
    queries = (
        "How do I perform a borescope inspection of compressor blades?",
        "How does data fusion improve remaining useful life prediction?",
        "HPC outlet temperature T30 and pressure Ps30 degradation",
    )
    for test_query in queries:
        print(f"\nQuery: {test_query}")
        for hit in retrieve(test_query, top_k=3):
            print(
                f"[{hit['id']}] {hit['source']} p.{hit['page']} | "
                f"dense={hit['score']:.3f} BM25={hit['bm25_score']:.2f}"
            )
            print(f"  {hit['text'][:180]}...")
