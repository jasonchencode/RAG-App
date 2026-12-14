from functools import lru_cache
import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from custom_types import RetrievedChunk
from data_loader import EMBED_DIM

load_dotenv()

DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_UPSERT_BATCH_SIZE = 100


def get_default_qdrant_url() -> str:
    raw = os.getenv("QDRANT_URL")
    if raw and raw.strip():
        return raw.strip()
    return DEFAULT_QDRANT_URL


class QdrantStorage: 
    # Initialize Qdrant client and optionally create collection if it does not exist
    def __init__(
        self,
        url: str | None = None,
        collection: str = "docs",
        dim: int = EMBED_DIM,
        ensure_collection: bool = True,
    ):
        resolved_url = get_default_qdrant_url() if url is None else url
        self.url = resolved_url
        if resolved_url == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(url=resolved_url, timeout=30) # if no response, wait 30 seconds before raising an error
        self.collection = collection
        self.dim = dim
        if ensure_collection:
            self.ensure_collection()

    def is_healthy(self) -> bool:
        self.client.get_collections()
        return True

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
        if self.url != ":memory:":
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name="source",
                field_schema=PayloadSchemaType.KEYWORD,
            )

    def recreate_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(collection_name=self.collection)
        self.ensure_collection()

    # Upsert vectors and metadata in collection in safe batches
    def upsert(
        self,
        ids,
        vectors,
        payloads,
        batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    ) -> None:
        if not (len(ids) == len(vectors) == len(payloads)):
            raise ValueError(
                f"Mismatched upsert lengths: ids={len(ids)}, vectors={len(vectors)}, payloads={len(payloads)}"
            )
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if not ids:
            return

        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            points = [
                PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i])
                for i in range(start, min(end, len(ids)))
            ]
            self.client.upsert(self.collection, points=points, wait=True)

    # Delete all points for a source, or only stale points from older ingests when exclude_ingest_id is set
    def delete_by_source(self, source_id: str, exclude_ingest_id: str | None = None) -> None:
        must_not = (
            [FieldCondition(key="ingest_id", match=MatchValue(value=exclude_ingest_id))]
            if exclude_ingest_id is not None
            else None
        )
        self.client.delete(
            collection_name=self.collection,
            points_selector=FilterSelector(
                filter=Filter(
                    must=[FieldCondition(key="source", match=MatchValue(value=source_id))],
                    must_not=must_not,
                )
            ),
            wait=True,
        )

    # Search for most similar vectors to a query embedding
    def search(
        self,
        query_vector,
        top_k: int = 5,
        score_threshold: float | None = None,
    ):
        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            with_payload=True,
            limit=top_k,
            score_threshold=score_threshold,
        ).points
        chunks: list[RetrievedChunk] = []
        contexts: list[str] = []
        ordered_sources: dict[str, None] = {}

        # Preserve retrieval rank order and per-chunk metadata, defaulting cleanly for legacy points
        for r in results:
            payload = getattr(r, "payload", None) or {}
            text = payload.get("text", "")
            if not text:
                continue
            source = payload.get("source", "")
            page_number = payload.get("page_number")
            page_end = payload.get("page_end", page_number)
            chunk = RetrievedChunk(
                chunk_id=str(getattr(r, "id", "")),
                text=text,
                source=source,
                score=float(getattr(r, "score", 0.0)),
                rank=len(chunks) + 1,
                chunk_index=payload.get("chunk_index"),
                page_number=page_number,
                page_end=page_end,
            )
            chunks.append(chunk)
            contexts.append(text)
            if source:
                ordered_sources[source] = None

        return {
            "contexts": contexts,
            "sources": list(ordered_sources.keys()),
            "chunks": chunks,
        }


@lru_cache(maxsize=4)
def _cached_qdrant_storage(
    url: str,
    collection: str,
    dim: int,
) -> QdrantStorage:
    return QdrantStorage(url=url, collection=collection, dim=dim, ensure_collection=True)


def get_qdrant_storage(
    url: str | None = None,
    collection: str = "docs",
    dim: int = EMBED_DIM,
) -> QdrantStorage:
    resolved_url = get_default_qdrant_url() if url is None else url
    return _cached_qdrant_storage(resolved_url, collection, dim)


get_qdrant_storage.cache_clear = _cached_qdrant_storage.cache_clear  # type: ignore[attr-defined]

