from typing import Any

_reranker_model = None


def get_reranker_model():
    global _reranker_model
    if _reranker_model is None:
        try:
            from sentence_transformers import CrossEncoder
            _reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)
        except Exception as e:
            print(f"Warning: Cross-encoder reranker could not be loaded: {str(e)}. Using fallback scoring.")
            _reranker_model = False
    return _reranker_model


def rerank_chunks(query: str, chunks: list[dict[str, Any]], top_k: int = 8) -> list[dict[str, Any]]:
    if not chunks:
        return []

    model = get_reranker_model()
    if model:
        pairs = [[query, chunk.get("content", "")] for chunk in chunks]
        scores = model.predict(pairs)
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)
        
        sorted_chunks = sorted(chunks, key=lambda c: c.get("rerank_score", 0.0), reverse=True)
        return sorted_chunks[:top_k]
    
    # Fallback to vector similarity score sorting
    sorted_chunks = sorted(chunks, key=lambda c: c.get("score", 0.0), reverse=True)
    return sorted_chunks[:top_k]
