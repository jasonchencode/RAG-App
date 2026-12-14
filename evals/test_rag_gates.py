"""Pytest suite for offline eval harness contract checks and opt-in live RAG pass/fail gates."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from custom_types import RAGQueryResult, RAGSearchResult, RetrievedChunk
from evals.dataset import EvalCase, ExpectedSource, load_eval_dataset, resolve_corpus_paths
from evals.deepeval_metrics import DeepEvalSummary, build_metrics_for_case, evaluate_with_deepeval
from evals.retrieval_metrics import evaluate_retrieval_results, sweep_score_thresholds
from evals.run_eval import (
    EvalGates,
    EvalReport,
    EvalRunConfig,
    evaluate_gates,
    render_markdown_report,
    run_full_evaluation,
    save_report,
)
from evals.runner import IngestionTiming, StageLatencies, TimedRAGResult, summarize_latencies


def test_golden_dataset_loads_and_resolves_corpus():
    dataset = load_eval_dataset()
    paths = resolve_corpus_paths(dataset)
    assert len(dataset.cases) >= 10
    assert len(paths) == len(dataset.corpus_files)
    assert all(p.is_file() for p in paths)


def test_gate_evaluation_passes_and_fails_accurately(tmp_path: Path):
    cases = [
        EvalCase(
            id="c1",
            category="single_fact",
            question="Where did Jason study?",
            ground_truth="Queen's University",
            expected_sources=[ExpectedSource(source="resume.pdf", page_number=1)],
        ),
        EvalCase(
            id="c2",
            category="out_of_domain",
            question="Sourdough recipe?",
            ground_truth="Not in docs.",
            expected_sources=[],
            should_abstain=True,
        ),
    ]
    good_results = [
        TimedRAGResult(
            question=cases[0].question,
            search_result=RAGSearchResult(
                chunks=[
                    RetrievedChunk(
                        chunk_id="id1",
                        text="Queen's University",
                        source="resume.pdf",
                        score=0.85,
                        rank=1,
                        page_number=1,
                        page_end=1,
                    )
                ],
                sources=["resume.pdf"],
            ),
            query_result=RAGQueryResult(answer="Queen's University", sources=["resume.pdf"], num_contexts=1),
            timings=StageLatencies(embed_ms=80.0, search_ms=10.0, generate_ms=400.0, total_ms=490.0),
        ),
        TimedRAGResult(
            question=cases[1].question,
            search_result=RAGSearchResult(chunks=[], sources=[]),
            query_result=RAGQueryResult(answer="No relevant info.", sources=[], num_contexts=0),
            timings=StageLatencies(embed_ms=70.0, search_ms=8.0, generate_ms=0.0, total_ms=78.0),
        ),
    ]

    retrieval = evaluate_retrieval_results(cases, good_results, k=5, score_threshold=0.3)
    latency = summarize_latencies(good_results, exclude_first_warmup=False)
    deepeval = DeepEvalSummary(
        judge_model="gpt-4o",
        num_evaluated=2,
        metric_averages={
            "contextual_precision": 0.90,
            "contextual_recall": 0.90,
            "faithfulness": 0.95,
            "answer_relevancy": 0.90,
        },
        metric_pass_rates={
            "contextual_precision": 1.0,
            "contextual_recall": 1.0,
            "faithfulness": 1.0,
            "answer_relevancy": 1.0,
        },
        overall_pass_rate=1.0,
        per_case=[],
    )

    passing_checks = evaluate_gates(retrieval, latency, deepeval=deepeval, gates=EvalGates())
    assert all(c.passed for c in passing_checks)

    # Tight latency budget should trigger a single latency gate failure
    tight_checks = evaluate_gates(
        retrieval,
        latency,
        deepeval=deepeval,
        gates=EvalGates(max_p95_total_ms=100.0),
    )
    by_name = {c.name: c for c in tight_checks}
    assert by_name["p95_total_ms"].passed is False

    # Verify JSON + Markdown report rendering & persistence
    report = EvalReport(
        timestamp_utc="2026-12-14T00:00:00+00:00",
        dataset_name="unit_test",
        dataset_version="1.0",
        config=EvalRunConfig(
            qdrant_url=":memory:",
            collection="docs_eval",
            top_k=5,
            score_threshold=0.3,
            llm_model="gpt-4o-mini",
            temperature=0.0,
            seed=42,
            judge_model="gpt-4o",
            retrieve_only=False,
            skip_deepeval=False,
        ),
        ingestion=IngestionTiming(num_files=1, num_chunks=1, load_ms=10.0, embed_ms=50.0, upsert_ms=5.0, total_ms=65.0),
        retrieval=retrieval,
        threshold_sweep=sweep_score_thresholds(cases, good_results, k=5, thresholds=[None, 0.3]),
        latency=latency,
        deepeval=deepeval,
        gate_checks=passing_checks,
        passed=True,
    )
    json_path, md_path = save_report(report, output_dir=tmp_path)
    assert json_path.is_file() and md_path.is_file()
    md_text = render_markdown_report(report)
    assert "RAG Evaluation Report — PASSED" in md_text
    assert "deepeval_faithfulness" in md_text


@pytest.mark.live_eval
@pytest.mark.skipif(
    os.getenv("RUN_LIVE_EVAL") != "1",
    reason="Set RUN_LIVE_EVAL=1 to execute live OpenAI + DeepEval RAG benchmark gates.",
)
def test_live_rag_benchmark_gates():
    dataset = load_eval_dataset()
    use_in_memory = os.getenv("EVAL_IN_MEMORY", "1") == "1"
    report = run_full_evaluation(
        dataset=dataset,
        qdrant_url=":memory:" if use_in_memory else None,
        skip_deepeval=os.getenv("EVAL_SKIP_DEEPEVAL") == "1",
    )
    failed = [c for c in report.gate_checks if not c.passed]
    assert report.passed, f"RAG evaluation gates failed: {failed}"
