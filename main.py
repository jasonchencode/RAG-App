import logging
import os
import uuid
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
import inngest
import inngest.fast_api

from custom_types import RAGChunkAndSrc, RAGQueryResult, RAGSearchResult, RAGUpsertResult
from data_loader import embed_texts, load_and_chunk_pdf
from rag_pipeline import generate_answer, retrieve_context
from vector_db import get_qdrant_storage


load_dotenv()


def _is_inngest_production() -> bool:
    return os.getenv("INNGEST_IS_PRODUCTION", "false").strip().lower() in ("1", "true", "yes")


# Initialize Inngest client for background workflows
inngest_client = inngest.Inngest(
    app_id="rag_app",
    logger=logging.getLogger("uvicorn"),
    is_production=_is_inngest_production(),
    serializer=inngest.PydanticSerializer()
)

# Ingest a PDF by chunking, embedding, and storing it in the vector database
@inngest_client.create_function(
    fn_id="RAG: Ingest PDF",
    trigger=inngest.TriggerEvent(event="rag/ingest_pdf")
)
async def rag_ingest_pdf(ctx: inngest.Context):
    # Load a PDF and split it into text chunks
    def _load(ctx: inngest.Context) -> RAGChunkAndSrc:
        pdf_path = ctx.event.data["pdf_path"]
        source_id = ctx.event.data.get("source_id", pdf_path)
        chunks = load_and_chunk_pdf(pdf_path)
        return RAGChunkAndSrc(chunks=chunks, source_id=source_id)

    # Embed chunks and upsert them into Qdrant, then prune any stale chunks from older versions
    def _upsert(chunks_and_src: RAGChunkAndSrc) -> RAGUpsertResult:
        chunks = chunks_and_src.chunks
        source_id = chunks_and_src.source_id
        if not chunks:
            logging.getLogger("uvicorn").warning(
                "No extractable text chunks found for source_id=%s; skipping upsert.",
                source_id,
            )
            return RAGUpsertResult(ingested=0)
        ingest_id = str(uuid.uuid4())
        texts = [chunk.text for chunk in chunks]
        vecs = embed_texts(texts)
        # UUID v5 keeps IDs deterministic per chunk position; ingest_id lets us prune orphaned tail chunks
        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{chunk.chunk_index}"))
            for chunk in chunks
        ]
        payloads = [
            {
                "source": source_id,
                "text": chunk.text,
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "page_end": chunk.page_end,
                "ingest_id": ingest_id,
            }
            for chunk in chunks
        ]
        storage = get_qdrant_storage()
        storage.upsert(ids, vecs, payloads)
        if source_id is not None:
            storage.delete_by_source(source_id, exclude_ingest_id=ingest_id)
        return RAGUpsertResult(ingested=len(chunks))


    chunks_and_src = await ctx.step.run("load-and-chunk", lambda: _load(ctx), output_type=RAGChunkAndSrc)
    ingested = await ctx.step.run("embed-and-upsert", lambda: _upsert(chunks_and_src), output_type=RAGUpsertResult)
    return ingested.model_dump()

# Answer a question using retrieved document context
@inngest_client.create_function(
    fn_id="RAG: Query PDF",
    trigger=inngest.TriggerEvent(event="rag/query_pdf_ai")
)
async def rag_query_pdf(ctx: inngest.Context):
    question = ctx.event.data["question"]
    top_k = ctx.event.data.get("top_k", 5)

    if "score_threshold" in ctx.event.data:
        score_threshold = ctx.event.data["score_threshold"]
        search_fn = lambda: retrieve_context(question, top_k, score_threshold=score_threshold)
    else:
        search_fn = lambda: retrieve_context(question, top_k)

    search_result = await ctx.step.run(
        "search-documents",
        search_fn,
        output_type=RAGSearchResult
    )
    
    result = await ctx.step.run(
        "generate-answer",
        lambda: generate_answer(search_result, question),
        output_type=RAGQueryResult
    )
    
    return result.model_dump()


app = FastAPI()

# Liveness health check endpoint
@app.get("/")
def health():
    return {"status": "ok"}


# Readiness check verifying Qdrant connectivity
@app.get("/ready")
def readiness():
    try:
        get_qdrant_storage().is_healthy()
        return {"status": "ready", "qdrant": "ok"}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Qdrant unavailable: {exc}") from exc

inngest.fast_api.serve(app, inngest_client, [rag_ingest_pdf, rag_query_pdf])
