from config import settings

try:
    import google.generativeai as genai
    if settings.GEMINI_API_KEY:
        genai.configure(api_key=settings.GEMINI_API_KEY)
except ImportError:
    genai = None


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    if not texts:
        return []

    if not settings.GEMINI_API_KEY or not genai:
        # Deterministic pseudo-embedding for testing / offline mode (768d)
        return [[0.01 * ((i + j) % 100) for j in range(settings.VECTOR_DIMENSION)] for i in range(len(texts))]

    embeddings: list[list[float]] = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        result = genai.embed_content(
            model=settings.GEMINI_EMBEDDING_MODEL,
            content=batch,
            task_type=task_type,
        )
        batch_embeddings = result["embedding"]
        embeddings.extend(batch_embeddings)

    return embeddings


def embed_query(query: str) -> list[float]:
    if not settings.GEMINI_API_KEY or not genai:
        return [0.01 * (j % 100) for j in range(settings.VECTOR_DIMENSION)]

    result = genai.embed_content(
        model=settings.GEMINI_EMBEDDING_MODEL,
        content=query,
        task_type="RETRIEVAL_QUERY",
    )
    return result["embedding"]
