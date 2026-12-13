from functools import lru_cache
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

from custom_types import RetrievedChunk

class QdrantStorage: 
    # Initialize Qdrant client and optionally create collection if it does not exist
    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection: str = "docs",
        dim: int = 3072,
        ensure_collection: bool = True,
    ):
        self.client = QdrantClient(url=url, timeout=30) # if no response, wait 30 seconds before raising an error
        self.collection = collection
        self.dim = dim
        if ensure_collection:
            self.ensure_collection()

    def ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=self.dim, distance=Distance.COSINE),
            )
    # Upsert vectors and metadata in collection
    def upsert(self, ids, vectors, payloads):
        points = [PointStruct(id=ids[i], vector=vectors[i], payload=payloads[i]) for i in range(len(ids))]
        self.client.upsert(self.collection, points=points)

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
def get_qdrant_storage(
    url: str = "http://localhost:6333",
    collection: str = "docs",
    dim: int = 3072,
) -> QdrantStorage:
    return QdrantStorage(url=url, collection=collection, dim=dim, ensure_collection=True)

