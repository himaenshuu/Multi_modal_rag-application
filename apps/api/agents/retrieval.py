import json
from typing import Any
from config import settings
from services.embeddings import embed_query
from services.qdrant import search_vectors
from services.reranker import rerank_chunks

try:
    import google.generativeai as genai
except ImportError:
    genai = None


def rewrite_query(query: str) -> list[str]:
    if not settings.GEMINI_API_KEY or not genai:
        return [query]

    try:
        model = genai.GenerativeModel(
            settings.GEMINI_LLM_MODEL,
            generation_config={"response_mime_type": "application/json"}
        )
        prompt = (
            f"You are a query expansion module for a high-precision multimodal RAG retrieval engine. "
            f"Given the user query: \"{query}\", generate 2 distinct rephrased search queries optimized for vector similarity search. "
            f"Return JSON format: {{\"queries\": [\"query 1\", \"query 2\"]}}"
        )
        response = model.generate_content(prompt)
        parsed = json.loads(response.text)
        queries = parsed.get("queries", [])
        return [query] + [q for q in queries if isinstance(q, str) and q.strip()]
    except Exception as e:
        print(f"Query rewrite warning ({str(e)}). Using original query.")
        return [query]


def retrieve_context(
    query: str,
    user_id: str,
    document_ids: list[str] | None = None,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    query_variants = rewrite_query(query)

    all_hits: dict[str, dict[str, Any]] = {}
    for q_text in query_variants[:3]:
        q_vec = embed_query(q_text)
        hits = search_vectors(
            query_vector=q_vec,
            user_id=user_id,
            document_ids=document_ids,
            limit=top_k * 2,
        )
        for hit in hits:
            pid = hit["point_id"]
            if pid not in all_hits or hit["score"] > all_hits[pid]["score"]:
                all_hits[pid] = hit

    candidate_chunks = list(all_hits.values())
    reranked_chunks = rerank_chunks(query=query, chunks=candidate_chunks, top_k=top_k)
    return reranked_chunks
