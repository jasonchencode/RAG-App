"""Isolated evaluation runner with clean Qdrant setup and stage-level latency tracking."""

from __future__ import annotations

import math
import os
from pathlib import Path
import time
import uuid

from openai import OpenAI
import pydantic

from custom_types import RAGQueryResult, RAGSearchResult
from data_loader import EMBED_DIM, embed_texts, load_and_chunk_pdf
from rag_pipeline import (
    DEFAULT_LLM_MODEL,
    generate_answer,
    get_default_score_threshold,
)
from vector_db import QdrantStorage

DEFAULT_EVAL_COLLECTION = "docs_eval"
DEFAULT_EVAL_TEMPERATURE = 0.0
DEFAULT_EVAL_SEED = 42
_UNSET = object()


class IngestionTiming(pydantic.BaseModel):
    num_files: int
    num_chunks: int
    load_ms: float
    embed_ms: float
    upsert_ms: float
    total_ms: float


class StageLatencies(pydantic.BaseModel):
    embed_ms: float
    search_ms: float
    generate_ms: float
    total_ms: float


class TimedRAGResult(pydantic.BaseModel):
    question: str
    search_result: RAGSearchResult
    query_result: RAGQueryResult | None = None
    timings: StageLatencies


class LatencyStats(pydantic.BaseModel):
    count: int
    mean_ms: float
    min_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float


class LatencySummary(pydantic.BaseModel):
    warmup_excluded: bool
    embed_ms: LatencyStats
    search_ms: LatencyStats
    generate_ms: LatencyStats
    total_ms: LatencyStats


def create_eval_storage(
    url: str | None = None,
    collection: str = DEFAULT_EVAL_COLLECTION,
    dim: int = EMBED_DIM,
    recreate: bool = True,
) -> QdrantStorage:
    """Create an isolated QdrantStorage instance for evals without touching the default 'docs' collection."""
    resolved_url = url or os.getenv("QDRANT_URL", "http://localhost:6333")
    storage = QdrantStorage(
        url=resolved_url,
        collection=collection,
        dim=dim,
        ensure_collection=not recreate,
    )
    if recreate:
        storage.recreate_collection()
    return storage


def ingest_pdfs_into_storage(
    pdf_paths: list[str | Path],
    storage: QdrantStorage,
    client: OpenAI | None = None,
) -> IngestionTiming:
    """Ingest PDFs directly into an eval QdrantStorage using the same chunking/payload schema as main.py."""
    load_ms = 0.0
    embed_ms = 0.0
    upsert_ms = 0.0
    total_chunks = 0

    for raw_path in pdf_paths:
        path = Path(raw_path)
        source_id = path.name

        t0 = time.perf_counter()
        chunks = load_and_chunk_pdf(str(path))
        load_ms += (time.perf_counter() - t0) * 1000.0

        if not chunks:
            continue

        ingest_id = str(uuid.uuid4())
        texts = [chunk.text for chunk in chunks]

        t1 = time.perf_counter()
        vectors = embed_texts(texts, client=client)
        embed_ms += (time.perf_counter() - t1) * 1000.0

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

        t2 = time.perf_counter()
        storage.upsert(ids, vectors, payloads)
        storage.delete_by_source(source_id, exclude_ingest_id=ingest_id)
        upsert_ms += (time.perf_counter() - t2) * 1000.0
        total_chunks += len(chunks)

    return IngestionTiming(
        num_files=len(pdf_paths),
        num_chunks=total_chunks,
        load_ms=round(load_ms, 2),
        embed_ms=round(embed_ms, 2),
        upsert_ms=round(upsert_ms, 2),
        total_ms=round(load_ms + embed_ms + upsert_ms, 2),
    )


def run_rag_query_timed(
    question: str,
    storage: QdrantStorage,
    top_k: int = 5,
    score_threshold: float | None | object = _UNSET,
    retrieve_only: bool = False,
    model: str = DEFAULT_LLM_MODEL,
    temperature: float = DEFAULT_EVAL_TEMPERATURE,
    seed: int | None = DEFAULT_EVAL_SEED,
    client: OpenAI | None = None,
) -> TimedRAGResult:
    """Run a single RAG query against the given storage and measure embed/search/generate latency separately."""
    resolved_threshold = (
        get_default_score_threshold()
        if score_threshold is _UNSET
        else score_threshold
    )

    t0 = time.perf_counter()
    query_embedding = embed_texts([question], client=client)[0]
    embed_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    raw_results = storage.search(
        query_embedding,
        top_k=top_k,
        score_threshold=resolved_threshold,
    )
    search_result = RAGSearchResult(
        chunks=raw_results["chunks"],
        sources=raw_results["sources"],
    )
    search_ms = (time.perf_counter() - t1) * 1000.0

    query_result: RAGQueryResult | None = None
    generate_ms = 0.0
    if not retrieve_only:
        t2 = time.perf_counter()
        query_result = generate_answer(
            search_result,
            question,
            client=client,
            model=model,
            temperature=temperature,
            seed=seed,
        )
        generate_ms = (time.perf_counter() - t2) * 1000.0

    total_ms = embed_ms + search_ms + generate_ms
    return TimedRAGResult(
        question=question,
        search_result=search_result,
        query_result=query_result,
        timings=StageLatencies(
            embed_ms=round(embed_ms, 2),
            search_ms=round(search_ms, 2),
            generate_ms=round(generate_ms, 2),
            total_ms=round(total_ms, 2),
        ),
    )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _compute_stats(values: list[float]) -> LatencyStats:
    if not values:
        return LatencyStats(
            count=0,
            mean_ms=0.0,
            min_ms=0.0,
            p50_ms=0.0,
            p95_ms=0.0,
            p99_ms=0.0,
            max_ms=0.0,
        )
    return LatencyStats(
        count=len(values),
        mean_ms=round(sum(values) / len(values), 2),
        min_ms=round(min(values), 2),
        p50_ms=round(_percentile(values, 50.0), 2),
        p95_ms=round(_percentile(values, 95.0), 2),
        p99_ms=round(_percentile(values, 99.0), 2),
        max_ms=round(max(values), 2),
    )


def summarize_latencies(
    results: list[TimedRAGResult],
    exclude_first_warmup: bool = False,
) -> LatencySummary:
    """Aggregate stage latencies across a batch of TimedRAGResult objects."""
    sample = results[1:] if (exclude_first_warmup and len(results) > 1) else results
    return LatencySummary(
        warmup_excluded=exclude_first_warmup and len(results) > 1,
        embed_ms=_compute_stats([r.timings.embed_ms for r in sample]),
        search_ms=_compute_stats([r.timings.search_ms for r in sample]),
        generate_ms=_compute_stats([r.timings.generate_ms for r in sample]),
        total_ms=_compute_stats([r.timings.total_ms for r in sample]),
    )
