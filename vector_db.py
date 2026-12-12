from functools import lru_cache
from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct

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
    def search(self, query_vector, top_k: int = 5):
        results = self.client.query_points(
            collection_name=self.collection,
            query=query_vector,
            with_payload=True,
            limit=top_k
        ).points
        contexts = []
        sources = set()

        # Extract relevant text and sources from results, defaulting to empty values if missing
        for r in results:
            payload = getattr(r, "payload", None) or {}
            text = payload.get("text", "")
            source = payload.get("source", "")
            if text:
                contexts.append(text)
                sources.add(source)

        return {"contexts": contexts, "sources": list(sources)}


@lru_cache(maxsize=4)
def get_qdrant_storage(
    url: str = "http://localhost:6333",
    collection: str = "docs",
    dim: int = 3072,
) -> QdrantStorage:
    return QdrantStorage(url=url, collection=collection, dim=dim, ensure_collection=True)

