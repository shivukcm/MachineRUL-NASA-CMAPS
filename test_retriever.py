import numpy as np

import retriever


def make_retriever(monkeypatch):
    chunks = [
        {
            "id": "D1", "source": "FAA", "page": 10, "section": "Inspection",
            "doc_type": "faa_manual", "topics": ["engine", "inspection"],
            "text": "Compressor blade borescope inspection procedure and limits",
        },
        {
            "id": "D2", "source": "FAA", "page": 11, "section": "Inspection",
            "doc_type": "faa_manual", "topics": ["engine", "inspection"],
            "text": "Compressor blade borescope inspection procedure and acceptance limits",
        },
        {
            "id": "D3", "source": "NASA", "page": 2, "section": "Methods",
            "doc_type": "research_paper", "topics": ["prognostics"],
            "text": "Deep learning models estimate remaining useful life RUL",
        },
    ]
    embeddings = np.asarray([
        [1.0, 0.0, 0.0],
        [0.99, 0.1, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    monkeypatch.setattr(
        retriever, "ollama_embed", lambda inputs: [[1.0, 0.0, 0.0]]
    )
    return retriever.AdvancedRetriever(chunks, embeddings)


def test_retrieval_strategies_preserve_result_schema(monkeypatch):
    engine = make_retriever(monkeypatch)
    query = "compressor inspection remaining useful life"

    dense = engine.retrieve(query, top_k=2, strategy="dense")
    lexical = engine.retrieve(query, top_k=2, strategy="bm25")
    hybrid = engine.retrieve(query, top_k=2, strategy="hybrid")

    assert [hit["id"] for hit in dense] == ["D1", "D2"]
    assert lexical[0]["bm25_score"] > 0
    assert lexical[0]["dense_score"] == 0
    assert len(hybrid) == 2
    assert all(hit["rrf_score"] > 0 for hit in hybrid)


def test_metadata_filter_restricts_candidate_set(monkeypatch):
    engine = make_retriever(monkeypatch)

    hits = engine.retrieve(
        "compressor inspection", top_k=3, doc_types=["research_paper"]
    )

    assert [hit["id"] for hit in hits] == ["D3"]
    assert hits[0]["source"] == "NASA"


def test_mmr_selects_diverse_evidence_instead_of_near_duplicate(monkeypatch):
    engine = make_retriever(monkeypatch)

    hits = engine.retrieve(
        "compressor inspection remaining useful life", top_k=2, strategy="hybrid"
    )

    assert [hit["id"] for hit in hits] == ["D1", "D3"]
    assert len({hit["source"] for hit in hits}) == 2
