"""Hybrid retrieval with graceful keyword-only fallback when Qdrant/Ollama is offline."""
from backend.config import VECTOR_TOP_K, KEYWORD_TOP_K, FINAL_TOP_K
from backend.storage import search_keyword, get_chunk
from backend.vectorstore.qdrant_store import search as vector_search
from backend.logger import log_stage

def hybrid_search(query, limit=None, paper_ids=None):
    vector_hits = []
    try:
        raw_vectors = vector_search(query, VECTOR_TOP_K, paper_ids=paper_ids)
        best_by_chunk = {}
        for item in raw_vectors:
            cid = int(item["id"])
            if cid not in best_by_chunk or item["score"] > best_by_chunk[cid]["score"]:
                best_by_chunk[cid] = item
        vector_hits = sorted(best_by_chunk.values(), key=lambda x: x["score"], reverse=True)
    except Exception as exc:
        log_stage("retrieval", "VECTOR_SEARCH", "WARNING", f"Keyword fallback used: {exc}")

    keyword_hits = search_keyword(query, KEYWORD_TOP_K, paper_ids=paper_ids)
    scores, records = {}, {}
    # Reciprocal Rank Fusion combines ranks, not incompatible raw score scales.
    for rank, item in enumerate(vector_hits, 1):
        cid = int(item["id"])
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + rank)
        records[cid] = item
    for rank, item in enumerate(keyword_hits, 1):
        cid = int(item["id"])
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (60 + rank)
        records[cid] = item

    ranked = sorted(scores, key=scores.get, reverse=True)[:(limit or FINAL_TOP_K)]
    output = []
    for cid in ranked:
        row = get_chunk(cid)
        if row:
            row["score"] = scores[cid]
            output.append(row)
    return output
