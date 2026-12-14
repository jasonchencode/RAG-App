"""Unified RAG benchmark runner: ingestion, IR metrics, DeepEval judges, latency, and pass/fail gates."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Literal

import pydantic

from evals.dataset import EvalDataset, load_eval_dataset, resolve_corpus_paths
from evals.deepeval_metrics import (
    DEFAULT_METRIC_THRESHOLDS,
    DeepEvalSummary,
    evaluate_with_deepeval,
    get_default_judge_model,
)
from evals.retrieval_metrics import (
    RetrievalEvaluationSummary,
    ThresholdSweepRow,
    _filter_timed_result_by_threshold,
    _format_sweep_table,
    evaluate_retrieval_results,
    sweep_score_thresholds,
)
from evals.runner import (
    DEFAULT_EVAL_COLLECTION,
    DEFAULT_EVAL_SEED,
    DEFAULT_EVAL_TEMPERATURE,
    IngestionTiming,
    LatencySummary,
    TimedRAGResult,
    create_eval_storage,
    ingest_pdfs_into_storage,
    run_rag_query_timed,
    summarize_latencies,
)
from rag_pipeline import DEFAULT_LLM_MODEL, get_default_score_threshold

DEFAULT_REPORT_DIR = Path(__file__).resolve().parent / "reports"


class EvalGates(pydantic.BaseModel):
    min_precision_at_k: float = 0.70
    min_recall_at_k: float = 0.80
    min_hit_rate_at_k: float = 0.85
    min_mrr_at_k: float = 0.75
    min_ood_abstention_rate: float = 0.80
    min_contextual_precision: float = DEFAULT_METRIC_THRESHOLDS["contextual_precision"]
    min_contextual_recall: float = DEFAULT_METRIC_THRESHOLDS["contextual_recall"]
    min_faithfulness: float = DEFAULT_METRIC_THRESHOLDS["faithfulness"]
    min_answer_relevancy: float = DEFAULT_METRIC_THRESHOLDS["answer_relevancy"]
    max_p95_total_ms: float | None = 5000.0


class GateCheckResult(pydantic.BaseModel):
    name: str
    actual: float
    threshold: float
    operator: Literal[">=", "<="]
    passed: bool


class EvalRunConfig(pydantic.BaseModel):
    qdrant_url: str
    collection: str
    top_k: int
    score_threshold: float | None
    llm_model: str
    temperature: float
    seed: int | None
    judge_model: str | None
    retrieve_only: bool
    skip_deepeval: bool


class EvalReport(pydantic.BaseModel):
    timestamp_utc: str
    dataset_name: str
    dataset_version: str
    config: EvalRunConfig
    ingestion: IngestionTiming
    retrieval: RetrievalEvaluationSummary
    threshold_sweep: list[ThresholdSweepRow] = pydantic.Field(default_factory=list)
    latency: LatencySummary
    deepeval: DeepEvalSummary | None = None
    gate_checks: list[GateCheckResult] = pydantic.Field(default_factory=list)
    passed: bool = True


def evaluate_gates(
    retrieval: RetrievalEvaluationSummary,
    latency: LatencySummary,
    deepeval: DeepEvalSummary | None = None,
    gates: EvalGates | None = None,
) -> list[GateCheckResult]:
    """Evaluate retrieval, DeepEval, and latency metrics against release pass/fail thresholds."""
    g = gates or EvalGates()
    checks: list[GateCheckResult] = [
        GateCheckResult(
            name=f"precision@{retrieval.k}",
            actual=retrieval.mean_precision_at_k,
            threshold=g.min_precision_at_k,
            operator=">=",
            passed=retrieval.mean_precision_at_k >= g.min_precision_at_k,
        ),
        GateCheckResult(
            name=f"recall@{retrieval.k}",
            actual=retrieval.mean_recall_at_k,
            threshold=g.min_recall_at_k,
            operator=">=",
            passed=retrieval.mean_recall_at_k >= g.min_recall_at_k,
        ),
        GateCheckResult(
            name=f"hit_rate@{retrieval.k}",
            actual=retrieval.hit_rate_at_k,
            threshold=g.min_hit_rate_at_k,
            operator=">=",
            passed=retrieval.hit_rate_at_k >= g.min_hit_rate_at_k,
        ),
        GateCheckResult(
            name=f"mrr@{retrieval.k}",
            actual=retrieval.mrr_at_k,
            threshold=g.min_mrr_at_k,
            operator=">=",
            passed=retrieval.mrr_at_k >= g.min_mrr_at_k,
        ),
    ]

    if retrieval.ood_abstention_rate is not None:
        checks.append(
            GateCheckResult(
                name="ood_abstention_rate",
                actual=retrieval.ood_abstention_rate,
                threshold=g.min_ood_abstention_rate,
                operator=">=",
                passed=retrieval.ood_abstention_rate >= g.min_ood_abstention_rate,
            )
        )

    if deepeval is not None:
        deepeval_gate_map = {
            "contextual_precision": g.min_contextual_precision,
            "contextual_recall": g.min_contextual_recall,
            "faithfulness": g.min_faithfulness,
            "answer_relevancy": g.min_answer_relevancy,
        }
        for metric_name, min_val in deepeval_gate_map.items():
            if metric_name in deepeval.metric_averages:
                actual = deepeval.metric_averages[metric_name]
                checks.append(
                    GateCheckResult(
                        name=f"deepeval_{metric_name}",
                        actual=actual,
                        threshold=min_val,
                        operator=">=",
                        passed=actual >= min_val,
                    )
                )

    if g.max_p95_total_ms is not None and latency.total_ms.count > 0:
        checks.append(
            GateCheckResult(
                name="p95_total_ms",
                actual=latency.total_ms.p95_ms,
                threshold=g.max_p95_total_ms,
                operator="<=",
                passed=latency.total_ms.p95_ms <= g.max_p95_total_ms,
            )
        )

    return checks


def render_markdown_report(report: EvalReport) -> str:
    status_label = "PASSED" if report.passed else "FAILED"
    lines = [
        f"# RAG Evaluation Report — {status_label}",
        "",
        f"- **Timestamp (UTC):** {report.timestamp_utc}",
        f"- **Dataset:** `{report.dataset_name}` (v{report.dataset_version}, {report.retrieval.num_cases} cases)",
        f"- **Config:** `top_k={report.config.top_k}`, `score_threshold={report.config.score_threshold}`, "
        f"`llm={report.config.llm_model}` (`temp={report.config.temperature}`, `seed={report.config.seed}`), "
        f"`qdrant={report.config.qdrant_url}/{report.config.collection}`",
        "",
        "## Pass / Fail Gates",
        "",
        "| Gate | Actual | Threshold | Status |",
        "| :--- | ---: | ---: | :---: |",
    ]
    for check in report.gate_checks:
        icon = "PASS" if check.passed else "FAIL"
        lines.append(
            f"| `{check.name}` | {check.actual:.4f} | {check.operator} {check.threshold:.4f} | {icon} |"
        )

    lines.extend(
        [
            "",
            "## Deterministic Retrieval Metrics",
            "",
            f"- **Precision@{report.retrieval.k}:** {report.retrieval.mean_precision_at_k:.2%}",
            f"- **Recall@{report.retrieval.k}:** {report.retrieval.mean_recall_at_k:.2%}",
            f"- **Hit Rate@{report.retrieval.k}:** {report.retrieval.hit_rate_at_k:.2%}",
            f"- **MRR@{report.retrieval.k}:** {report.retrieval.mrr_at_k:.4f}",
            f"- **OOD Abstention Rate:** "
            f"{'n/a' if report.retrieval.ood_abstention_rate is None else f'{report.retrieval.ood_abstention_rate:.2%}'}",
            f"- **Score Bounds:** `min_answerable={report.retrieval.min_answerable_top_score}`, "
            f"`max_ood={report.retrieval.max_ood_top_score}`",
            "",
            "## Staged Latency (ms, warmup excluded)",
            "",
            "| Stage | Mean | p50 | p95 | p99 | Max |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for label, stats in (
        ("Query Embed", report.latency.embed_ms),
        ("Qdrant Search", report.latency.search_ms),
        ("LLM Generate", report.latency.generate_ms),
        ("Total", report.latency.total_ms),
    ):
        lines.append(
            f"| {label} | {stats.mean_ms:.2f} | {stats.p50_ms:.2f} | {stats.p95_ms:.2f} | {stats.p99_ms:.2f} | {stats.max_ms:.2f} |"
        )

    if report.deepeval is not None:
        lines.extend(
            [
                "",
                f"## DeepEval LLM-as-a-Judge (`{report.deepeval.judge_model}`)",
                "",
                f"- **Overall Case Pass Rate:** {report.deepeval.overall_pass_rate:.2%} ({report.deepeval.num_evaluated} cases)",
                "",
                "| Metric | Mean Score | Pass Rate |",
                "| :--- | ---: | ---: |",
            ]
        )
        for name, avg in report.deepeval.metric_averages.items():
            pr = report.deepeval.metric_pass_rates.get(name, 0.0)
            lines.append(f"| `{name}` | {avg:.4f} | {pr:.2%} |")

    if report.threshold_sweep:
        lines.extend(
            [
                "",
                "## Score Threshold Sweep",
                "",
                "```text",
                _format_sweep_table(report.threshold_sweep),
                "```",
            ]
        )

    return "\n".join(lines) + "\n"


def save_report(report: EvalReport, output_dir: str | Path = DEFAULT_REPORT_DIR) -> tuple[Path, Path]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "latest.json"
    md_path = out / "latest.md"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path


def run_full_evaluation(
    dataset: EvalDataset,
    qdrant_url: str | None = None,
    collection: str = DEFAULT_EVAL_COLLECTION,
    top_k: int = 5,
    score_threshold: float | None = None,
    use_default_threshold: bool = True,
    llm_model: str = DEFAULT_LLM_MODEL,
    temperature: float = DEFAULT_EVAL_TEMPERATURE,
    seed: int | None = DEFAULT_EVAL_SEED,
    judge_model: str | None = None,
    retrieve_only: bool = False,
    skip_deepeval: bool = False,
    gates: EvalGates | None = None,
    output_dir: str | Path | None = DEFAULT_REPORT_DIR,
) -> EvalReport:
    """Run end-to-end offline RAG benchmark: ingest -> warmup -> query -> IR -> DeepEval -> gates."""
    resolved_threshold = (
        get_default_score_threshold() if use_default_threshold and score_threshold is None else score_threshold
    )
    storage = create_eval_storage(url=qdrant_url, collection=collection, recreate=True)
    corpus_paths = resolve_corpus_paths(dataset)
    ingestion = ingest_pdfs_into_storage(corpus_paths, storage=storage)

    # Warmup query (excluded from latency metrics)
    if dataset.cases:
        run_rag_query_timed(
            dataset.cases[0].question,
            storage=storage,
            top_k=top_k,
            score_threshold=resolved_threshold,
            retrieve_only=retrieve_only,
            model=llm_model,
            temperature=temperature,
            seed=seed,
        )

    # 1. Run timed pipeline queries at the active score_threshold
    timed_results: list[TimedRAGResult] = [
        run_rag_query_timed(
            case.question,
            storage=storage,
            top_k=top_k,
            score_threshold=resolved_threshold,
            retrieve_only=retrieve_only,
            model=llm_model,
            temperature=temperature,
            seed=seed,
        )
        for case in dataset.cases
    ]
    latency = summarize_latencies(timed_results, exclude_first_warmup=False)
    latency = latency.model_copy(update={"warmup_excluded": bool(dataset.cases)})

    # 2. Compute deterministic IR metrics + unfiltered threshold sweep (fast retrieval pass only)
    unfiltered_results = (
        timed_results
        if resolved_threshold is None
        else [
            run_rag_query_timed(
                case.question,
                storage=storage,
                top_k=top_k,
                score_threshold=None,
                retrieve_only=True,
            )
            for case in dataset.cases
        ]
    )
    retrieval = evaluate_retrieval_results(
        dataset.cases,
        timed_results,
        k=top_k,
        score_threshold=resolved_threshold,
    )
    sweep_rows = sweep_score_thresholds(dataset.cases, unfiltered_results, k=top_k)

    # 3. Optional DeepEval LLM-as-a-Judge evaluation
    resolved_judge = None if (retrieve_only or skip_deepeval) else (judge_model or get_default_judge_model())
    deepeval_summary: DeepEvalSummary | None = None
    if resolved_judge is not None:
        g = gates or EvalGates()
        deepeval_summary = evaluate_with_deepeval(
            dataset.cases,
            timed_results,
            judge_model=resolved_judge,
            thresholds={
                "contextual_precision": g.min_contextual_precision,
                "contextual_recall": g.min_contextual_recall,
                "faithfulness": g.min_faithfulness,
                "answer_relevancy": g.min_answer_relevancy,
            },
        )

    gate_checks = evaluate_gates(
        retrieval=retrieval,
        latency=latency,
        deepeval=deepeval_summary,
        gates=gates,
    )

    report = EvalReport(
        timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        dataset_name=dataset.name,
        dataset_version=dataset.version,
        config=EvalRunConfig(
            qdrant_url=storage.url,
            collection=collection,
            top_k=top_k,
            score_threshold=resolved_threshold,
            llm_model=llm_model,
            temperature=temperature,
            seed=seed,
            judge_model=resolved_judge,
            retrieve_only=retrieve_only,
            skip_deepeval=skip_deepeval,
        ),
        ingestion=ingestion,
        retrieval=retrieval,
        threshold_sweep=sweep_rows,
        latency=latency,
        deepeval=deepeval_summary,
        gate_checks=gate_checks,
        passed=all(c.passed for c in gate_checks),
    )

    if output_dir is not None:
        save_report(report, output_dir=output_dir)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full RAG evaluation suite and pass/fail gates.")
    parser.add_argument("--dataset", default=None, help="Path to golden dataset JSON (default: evals/dataset.json)")
    parser.add_argument("--qdrant-url", default=None, help="Qdrant URL (default: QDRANT_URL or http://localhost:6333)")
    parser.add_argument("--in-memory", action="store_true", help="Use in-memory Qdrant instead of a Qdrant server")
    parser.add_argument("--collection", default=DEFAULT_EVAL_COLLECTION, help="Isolated eval collection name")
    parser.add_argument("--top-k", type=int, default=5, help="Top-k retrieval cutoff")
    parser.add_argument("--threshold", type=float, default=None, help="Override similarity score_threshold")
    parser.add_argument("--no-threshold", action="store_true", help="Disable similarity score thresholding")
    parser.add_argument("--judge-model", default=None, help="DeepEval judge model (default: DEEPEVAL_JUDGE_MODEL or gpt-4o)")
    parser.add_argument("--retrieve-only", action="store_true", help="Run retrieval metrics and threshold sweep only (no LLM calls)")
    parser.add_argument("--skip-deepeval", action="store_true", help="Run retrieval + generation + latency, skip DeepEval judge calls")
    parser.add_argument("--output-dir", default=str(DEFAULT_REPORT_DIR), help="Directory for latest.json and latest.md")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any pass/fail gate fails")
    args = parser.parse_args()

    dataset = load_eval_dataset(args.dataset) if args.dataset else load_eval_dataset()
    qdrant_url = ":memory:" if args.in_memory else args.qdrant_url

    report = run_full_evaluation(
        dataset=dataset,
        qdrant_url=qdrant_url,
        collection=args.collection,
        top_k=args.top_k,
        score_threshold=None if args.no_threshold else args.threshold,
        use_default_threshold=(not args.no_threshold and args.threshold is None),
        judge_model=args.judge_model,
        retrieve_only=args.retrieve_only,
        skip_deepeval=args.skip_deepeval,
        output_dir=args.output_dir,
    )

    print(render_markdown_report(report))
    if args.strict and not report.passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
