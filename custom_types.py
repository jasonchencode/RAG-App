import pydantic


# Represents a single document chunk extracted during ingestion
class RAGChunk(pydantic.BaseModel):
    text: str
    chunk_index: int
    page_number: int | None = None
    page_end: int | None = None


# Holds chunks and document identifiers
class RAGChunkAndSrc(pydantic.BaseModel):
    chunks: list[RAGChunk]
    source_id: str | None = None


# Reports how many chunks were ingested
class RAGUpsertResult(pydantic.BaseModel):
    ingested: int


# Represents a single retrieved chunk with rank and vector-search metadata
class RetrievedChunk(pydantic.BaseModel):
    chunk_id: str
    text: str
    source: str
    score: float
    rank: int
    chunk_index: int | None = None
    page_number: int | None = None
    page_end: int | None = None


# Contains retrieved chunks (single source of truth) and rank-ordered deduplicated sources
class RAGSearchResult(pydantic.BaseModel):
    chunks: list[RetrievedChunk] = pydantic.Field(default_factory=list)
    sources: list[str] = pydantic.Field(default_factory=list)

    @pydantic.model_validator(mode="before")
    @classmethod
    def _coerce_legacy_contexts(cls, data):
        if isinstance(data, dict) and "chunks" not in data and "contexts" in data:
            raw_sources = data.get("sources") or []
            fallback_source = raw_sources[0] if len(raw_sources) == 1 else ""
            data = {
                **data,
                "chunks": [
                    RetrievedChunk(
                        chunk_id="",
                        text=text,
                        source=fallback_source,
                        score=0.0,
                        rank=i + 1,
                    )
                    for i, text in enumerate(data["contexts"])
                ],
            }
        return data

    @property
    def contexts(self) -> list[str]:
        return [chunk.text for chunk in self.chunks]


# Represents the final RAG answer and supporting metadata
class RAGQueryResult(pydantic.BaseModel):
    answer: str
    sources: list[str]
    num_contexts: int
