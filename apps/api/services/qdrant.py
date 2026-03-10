import uuid
from typing import Any
from config import settings

_qdrant_client = None


def get_qdrant_client():
    global _qdrant_client
    if _qdrant_client is None:
        try:
            from qdrant_client import QdrantClient
            if settings.QDRANT_API_KEY:
                _qdrant_client = QdrantClient(
                    url=settings.QDRANT_URL,
                    api_key=settings.QDRANT_API_KEY,
                    timeout=10,
                )
            else:
                _qdrant_client = QdrantClient(
                    url=settings.QDRANT_URL,
                    timeout=10,
                )
        except ImportError:
            print("Warning: qdrant_client package not installed. Operating in mock mode.")
            return None
    return _qdrant_client


try:
    from qdrant_client.http import models as qmodels
except ImportError:
    qmodels = None


def init_qdrant_collection() -> None:
    try:
        client = get_qdrant_client()
        if not client or not qmodels:
            return
        collections = client.get_collections().collections
        exists = any(c.name == settings.QDRANT_COLLECTION for c in collections)

        if not exists:
            client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config=qmodels.VectorParams(
                    size=settings.VECTOR_DIMENSION,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            # Create payload indexes for fast tenant-isolated filtering
            client.create_payload_index(
                collection_name=settings.QDRANT_COLLECTION,
                field_name="user_id",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )
            client.create_payload_index(
                collection_name=settings.QDRANT_COLLECTION,
                field_name="document_id",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )
            client.create_payload_index(
                collection_name=settings.QDRANT_COLLECTION,
                field_name="modality",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )
    except Exception as e:
        print(f"Warning: Could not initialize Qdrant collection ({str(e)}). Ensure Qdrant is running.")


def upsert_points(
    vectors: list[list[float]],
    payloads: list[dict[str, Any]],
    point_ids: list[str] | None = None,
) -> list[str]:
    client = get_qdrant_client()
    if point_ids is None:
        point_ids = [str(uuid.uuid4()) for _ in vectors]

    points = [
        qmodels.PointStruct(
            id=pid,
            vector=vector,
            payload=payload,
        )
        for pid, vector, payload in zip(point_ids, vectors, payloads)
    ]

    client.upsert(
        collection_name=settings.QDRANT_COLLECTION,
        points=points,
        wait=True,
    )
    return point_ids


def search_vectors(
    query_vector: list[float],
    user_id: str,
    document_ids: list[str] | None = None,
    modality: str | None = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    client = get_qdrant_client()

    must_conditions: list[Any] = [
        qmodels.FieldCondition(
            key="user_id",
            match=qmodels.MatchValue(value=user_id),
        )
    ]

    if document_ids:
        must_conditions.append(
            qmodels.FieldCondition(
                key="document_id",
                match=qmodels.MatchAny(any=document_ids),
            )
        )

    if modality:
        must_conditions.append(
            qmodels.FieldCondition(
                key="modality",
                match=qmodels.MatchValue(value=modality),
            )
        )

    query_filter = qmodels.Filter(must=must_conditions)

    search_result = client.search(
        collection_name=settings.QDRANT_COLLECTION,
        query_vector=query_vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    )

    results = []
    for hit in search_result:
        payload = hit.payload or {}
        results.append({
            "point_id": str(hit.id),
            "score": float(hit.score),
            "document_id": payload.get("document_id", ""),
            "source_title": payload.get("source_title", ""),
            "modality": payload.get("modality", ""),
            "chunk_index": payload.get("chunk_index", 0),
            "content": payload.get("content", ""),
            "page_number": payload.get("page_number"),
            "section": payload.get("section"),
            "file_path": payload.get("file_path"),
            "language": payload.get("language"),
            "row_range": payload.get("row_range"),
        })

    return results


def delete_document_points(document_id: str, user_id: str) -> None:
    client = get_qdrant_client()
    client.delete(
        collection_name=settings.QDRANT_COLLECTION,
        points_selector=qmodels.FilterSelector(
            filter=qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="user_id",
                        match=qmodels.MatchValue(value=user_id),
                    ),
                    qmodels.FieldCondition(
                        key="document_id",
                        match=qmodels.MatchValue(value=document_id),
                    ),
                ]
            )
        ),
    )
