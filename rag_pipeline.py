"""Shared RAG operations for workflows and offline benchmarks."""

import os
from dotenv import load_dotenv
from openai import OpenAI

from custom_types import RAGQueryResult, RAGSearchResult
from data_loader import embed_texts, get_openai_client
from vector_db import QdrantStorage, get_qdrant_storage

load_dotenv()

DEFAULT_SCORE_THRESHOLD = 0.3
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_LLM_TEMPERATURE = 0.3
_UNSET = object()


def get_default_score_threshold() -> float | None:
    raw = os.getenv("RAG_SCORE_THRESHOLD")
    if raw is None:
        return DEFAULT_SCORE_THRESHOLD
    raw = raw.strip()
    if not raw or raw.lower() == "none":
        return None
    return float(raw)


def get_default_temperature() -> float:
    raw = os.getenv("RAG_LLM_TEMPERATURE")
    if raw is None or not raw.strip():
        return DEFAULT_LLM_TEMPERATURE
    return float(raw.strip())


# Search the vector database for relevant chunks
def retrieve_context(
    question: str,
    top_k: int = 5,
    score_threshold: float | None | object = _UNSET,
    storage: QdrantStorage | None = None,
) -> RAGSearchResult:
    resolved_threshold = (
        get_default_score_threshold()
        if score_threshold is _UNSET
        else score_threshold
    )
    query_embedding = embed_texts([question])[0]
    qdrant_storage = storage or get_qdrant_storage()
    results = qdrant_storage.search(
        query_embedding,
        top_k=top_k,
        score_threshold=resolved_threshold,
    )
    return RAGSearchResult(chunks=results["chunks"], sources=results["sources"])

# Generate a ChatGPT response solely from retrieved context
def generate_answer(
    search_result: RAGSearchResult,
    question: str,
    client: OpenAI | None = None,
    model: str = DEFAULT_LLM_MODEL,
    temperature: float | None = None,
    seed: int | None = None,
) -> RAGQueryResult:
    contexts = search_result.contexts
    sources = search_result.sources

    if not contexts:
        return RAGQueryResult(
            answer="I couldn't find any relevant information in the documents to answer your question.",
            sources=[],
            num_contexts=0
        )

    # Build context string
    context_str = "\n\n---\n\n".join(contexts)

    # Generate answer using OpenAI
    openai_client = client or get_openai_client()
    resolved_temperature = (
        get_default_temperature() if temperature is None else temperature
    )
    request_kwargs = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "You are a helpful assistant that answers questions based on the provided context. "
                           "Only use information from the context to answer. If the context doesn't contain "
                           "enough information to answer the question, say so."
            },
            {
                "role": "user",
                "content": f"Context:\n{context_str}\n\n---\n\nQuestion: {question}"
            }
        ],
        "temperature": resolved_temperature,
        "max_tokens": 1000,
    }
    if seed is not None:
        request_kwargs["seed"] = seed

    response = openai_client.chat.completions.create(**request_kwargs)

    # Guard against None content, model refusals, or empty choices so validation never fails
    message = response.choices[0].message if response.choices else None
    content = getattr(message, "content", None)
    refusal = getattr(message, "refusal", None)
    if content and content.strip():
        answer = content
    elif refusal and refusal.strip():
        answer = refusal
    else:
        answer = "I was unable to generate an answer from the retrieved context."

    return RAGQueryResult(answer=answer, sources=sources, num_contexts=len(contexts))

