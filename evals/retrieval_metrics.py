"""Deterministic IR retrieval metrics (Precision@k, Recall@k, Hit@k, MRR@k) and score-threshold sweep."""

from __future__ import annotations

import argparse
import pydantic

from custom_types import RAGSearchResult, RetrievedChunk
from evals.dataset import EvalCase, EvalDataset, ExpectedSource, load_eval_dataset, resolve_corpus_paths
from evals.runner import (
    DEFAULT_EVAL_COLLECTION,
    LatencySummary,
    TimedRAGResult,
    create_eval_storage,
    ingest_pdfs_into_storage,
    run_rag_query_timed,
    summarize_latencies,
)

DEFAULT_SWEEP_THRESHOLDS: list[float | None] = [
    None,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
]


class CaseRetrievalMetrics(pydantic.BaseModel):
    case_id: str
    category: str
    num_retrieved: int
    top_score: float | None = None
    precision_at_k: float | None = None
    recall_at_k: float | None = None
    hit_at_k: float | None = None
    mrr_at_k: float | None = None
    ood_abstained: bool | None = None


class RetrievalEvaluationSummary(pydantic.BaseModel):
    k: int
    score_threshold: float | None
    num_cases: int
    num_source_expected_cases: int
    num_ood_cases: int
    mean_precision_at_k: float
    mean_recall_at_k: float
    hit_rate_at_k: float
    mrr_at_k: float
    ood_abstention_rate: float | None = None
    min_answerable_top_score: float | None = None
    max_ood_top_score: float | None = None
    per_case: list[CaseRetrievalMetrics] = pydantic.Field(default_factory=list)


class ThresholdSweepRow(pydantic.BaseModel):
    score_threshold: float | None
    mean_precision_at_k: float
    mean_recall_at_k: float
    hit_rate_at_k: float
    mrr_at_k: float
    ood_abstention_rate: float | None = None


def chunk_matches_expected(chunk: RetrievedChunk, expected: ExpectedSource) -> bool:
    if chunk.source != expected.source:
        return False
    if expected.page_number is None:
        return True
    if chunk.page_number is None:
        return False
    page_end = chunk.page_end if chunk.page_end is not None else chunk.page_number
    return chunk.page_number <= expected.page_number <= page_end


def evaluate_retrieval_case(
    case: EvalCase,
    chunks: list[RetrievedChunk],
    k: int,
) -> CaseRetrievalMetrics:
    top_chunks = chunks[:k]
    top_score = top_chunks[0].score if top_chunks else None

    if case.category == "out_of_domain":
        return CaseRetrievalMetrics(
            case_id=case.id,
            category=case.category,
            num_retrieved=len(top_chunks),
            top_score=top_score,
            ood_abstained=(len(top_chunks) == 0),
        )

    relevant_flags = [
        any(chunk_matches_expected(chunk, exp) for exp in case.expected_sources)
        for chunk in top_chunks
    ]
    precision_at_k = (sum(relevant_flags) / len(top_chunks)) if top_chunks else 0.0

    matched_targets = sum(
        1
        for exp in case.expected_sources
        if any(chunk_matches_expected(chunk, exp) for chunk in top_chunks)
    )
    recall_at_k = matched_targets / len(case.expected_sources)
    hit_at_k = 1.0 if any(relevant_flags) else 0.0

    mrr_at_k = 0.0
    for idx, is_rel in enumerate(relevant_flags, start=1):
        if is_rel:
            mrr_at_k = 1.0 / idx
            break

    return CaseRetrievalMetrics(
        case_id=case.id,
        category=case.category,
        num_retrieved=len(top_chunks),
        top_score=top_score,
        precision_at_k=round(precision_at_k, 4),
        recall_at_k=round(recall_at_k, 4),
        hit_at_k=round(hit_at_k, 4),
        mrr_at_k=round(mrr_at_k, 4),
    )


def evaluate_retrieval_results(
    cases: list[EvalCase],
    results: list[TimedRAGResult],
    k: int = 5,
    score_threshold: float | None = None,
) -> RetrievalEvaluationSummary:
    if len(cases) != len(results):
        raise ValueError(f"Mismatched lengths: {len(cases)} cases vs {len(results)} results")

    per_case = [
        evaluate_retrieval_case(case, result.search_result.chunks, k=k)
        for case, result in zip(cases, results)
    ]

    src_cases = [m for m in per_case if m.category != "out_of_domain"]
    ood_cases = [m for m in per_case if m.category == "out_of_domain"]

    def _avg(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    answerable_scores = [
        m.top_score
        for m in per_case
        if m.category not in ("out_of_domain", "unanswerable_in_doc") and m.top_score is not None
    ]
    ood_scores = [m.top_score for m in ood_cases if m.top_score is not None]

    ood_abstention_rate = (
        round(sum(1 for m in ood_cases if m.ood_abstained) / len(ood_cases), 4)
        if ood_cases
        else None
    )

    return RetrievalEvaluationSummary(
        k=k,
        score_threshold=score_threshold,
        num_cases=len(cases),
        num_source_expected_cases=len(src_cases),
        num_ood_cases=len(ood_cases),
        mean_precision_at_k=_avg([m.precision_at_k for m in src_cases if m.precision_at_k is not None]),
        mean_recall_at_k=_avg([m.recall_at_k for m in src_cases if m.recall_at_k is not None]),
        hit_rate_at_k=_avg([m.hit_at_k for m in src_cases if m.hit_at_k is not None]),
        mrr_at_k=_avg([m.mrr_at_k for m in src_cases if m.mrr_at_k is not None]),
        ood_abstention_rate=ood_abstention_rate,
        min_answerable_top_score=round(min(answerable_scores), 4) if answerable_scores else None,
        max_ood_top_score=round(max(ood_scores), 4) if ood_scores else None,
        per_case=per_case,
    )


def _filter_timed_result_by_threshold(
    result: TimedRAGResult,
    threshold: float | None,
) -> TimedRAGResult:
    if threshold is None:
        return result
    filtered_chunks: list[RetrievedChunk] = []
    ordered_sources: dict[str, None] = {}
    for chunk in result.search_result.chunks:
        if chunk.score >= threshold:
            filtered_chunks.append(chunk.model_copy(update={"rank": len(filtered_chunks) + 1}))
            if chunk.source:
                ordered_sources[chunk.source] = None
    return result.model_copy(
        update={
            "search_result": RAGSearchResult(
                chunks=filtered_chunks,
                sources=list(ordered_sources.keys()),
            )
        }
    )


def sweep_score_thresholds(
    cases: list[EvalCase],
    unfiltered_results: list[TimedRAGResult],
    k: int = 5,
    thresholds: list[float | None] | None = None,
) -> list[ThresholdSweepRow]:
    """Sweep candidate score thresholds in memory from one unfiltered retrieval pass (0 extra API calls)."""
    candidate_thresholds = DEFAULT_SWEEP_THRESHOLDS if thresholds is None else thresholds
    rows: list[ThresholdSweepRow] = []
    for threshold in candidate_thresholds:
        filtered = [
            _filter_timed_result_by_threshold(res, threshold)
            for res in unfiltered_results
        ]
        summary = evaluate_retrieval_results(cases, filtered, k=k, score_threshold=threshold)
        rows.append(
            ThresholdSweepRow(
                score_threshold=threshold,
                mean_precision_at_k=summary.mean_precision_at_k,
                mean_recall_at_k=summary.mean_recall_at_k,
                hit_rate_at_k=summary.hit_rate_at_k,
                mrr_at_k=summary.mrr_at_k,
                ood_abstention_rate=summary.ood_abstention_rate,
            )
        )
    return rows


def run_retrieval_benchmark(
    dataset: EvalDataset,
    qdrant_url: str | None = None,
    collection: str = DEFAULT_EVAL_COLLECTION,
    top_k: int = 5,
    score_threshold: float | None = 0.3,
    run_sweep: bool = True,
) -> tuple[RetrievalEvaluationSummary, list[ThresholdSweepRow], LatencySummary]:
    storage = create_eval_storage(url=qdrant_url, collection=collection, recreate=True)
    corpus_paths = resolve_corpus_paths(dataset)
    ingest_pdfs_into_storage(corpus_paths, storage=storage)

    # Warmup query (excluded from latency summary)
    if dataset.cases:
        run_rag_query_timed(
            dataset.cases[0].question,
            storage=storage,
            top_k=top_k,
            score_threshold=None,
            retrieve_only=True,
        )

    unfiltered_results = [
        run_rag_query_timed(
            case.question,
            storage=storage,
            top_k=top_k,
            score_threshold=None,
            retrieve_only=True,
        )
        for case in dataset.cases
    ]

    latency_summary = summarize_latencies(unfiltered_results, exclude_first_warmup=False)
    filtered_results = [
        _filter_timed_result_by_threshold(res, score_threshold)
        for res in unfiltered_results
    ]
    summary = evaluate_retrieval_results(
        dataset.cases,
        filtered_results,
        k=top_k,
        score_threshold=score_threshold,
    )
    sweep_rows = (
        sweep_score_thresholds(dataset.cases, unfiltered_results, k=top_k)
        if run_sweep
        else []
    )
    return summary, sweep_rows, latency_summary


def _format_sweep_table(rows: list[ThresholdSweepRow]) -> str:
    header = f"{'Threshold':>10} | {'Prec@k':>7} | {'Rec@k':>7} | {'Hit@k':>7} | {'MRR@k':>7} | {'OOD Abstain':>11}"
    sep = "-" * len(header)
    lines = [header, sep]
    for row in rows:
        t_str = "None" if row.score_threshold is None else f"{row.score_threshold:.2f}"
        ood_str = "n/a" if row.ood_abstention_rate is None else f"{row.ood_abstention_rate:.2%}"
        lines.append(
            f"{t_str:>10} | {row.mean_precision_at_k:>7.2%} | {row.mean_recall_at_k:>7.2%} | "
            f"{row.hit_rate_at_k:>7.2%} | {row.mrr_at_k:>7.4f} | {ood_str:>11}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic IR retrieval metrics and threshold sweep.")
    parser.add_argument("--dataset", default=None, help="Path to golden dataset JSON (defaults to evals/dataset.json)")
    parser.add_argument("--qdrant-url", default=None, help="Qdrant URL (defaults to QDRANT_URL or http://localhost:6333)")
    parser.add_argument("--in-memory", action="store_true", help="Use local in-memory Qdrant instead of a Qdrant server")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k cutoff")
    parser.add_argument("--threshold", type=float, default=0.3, help="Active score threshold to evaluate")
    parser.add_argument("--no-sweep", action="store_true", help="Skip score-threshold sweep table")
    args = parser.parse_args()

    dataset = load_eval_dataset(args.dataset) if args.dataset else load_eval_dataset()
    qdrant_url = ":memory:" if args.in_memory else args.qdrant_url

    summary, sweep_rows, latency = run_retrieval_benchmark(
        dataset=dataset,
        qdrant_url=qdrant_url,
        top_k=args.top_k,
        score_threshold=args.threshold,
        run_sweep=not args.no_sweep,
    )

    print(f"=== Retrieval Summary (k={summary.k}, threshold={summary.score_threshold}) ===")
    print(f"Precision@{summary.k}: {summary.mean_precision_at_k:.2%}")
    print(f"Recall@{summary.k}:    {summary.mean_recall_at_k:.2%}")
    print(f"Hit Rate@{summary.k}:  {summary.hit_rate_at_k:.2%}")
    print(f"MRR@{summary.k}:       {summary.mrr_at_k:.4f}")
    if summary.ood_abstention_rate is not None:
        print(f"OOD Abstain:   {summary.ood_abstention_rate:.2%}")
    print(
        f"Score bounds:  min_answerable={summary.min_answerable_top_score}, "
        f"max_ood={summary.max_ood_top_score}"
    )
    print(
        f"Latency (p50/p95): embed={latency.embed_ms.p50_ms}/{latency.embed_ms.p95_ms}ms, "
        f"search={latency.search_ms.p50_ms}/{latency.search_ms.p95_ms}ms"
    )
    if sweep_rows:
        print("\n=== Score Threshold Sweep ===")
        print(_format_sweep_table(sweep_rows))


if __name__ == "__main__":
    main()
