"""DeepEval LLM-as-a-Judge evaluation for RAG retrieval and generation quality."""

from __future__ import annotations

import os
from typing import Any

# Disable DeepEval telemetry before importing deepeval
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from dotenv import load_dotenv
import pydantic

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.test_case import LLMTestCase

from evals.dataset import EvalCase
from evals.runner import TimedRAGResult

load_dotenv()

DEFAULT_JUDGE_MODEL = "gpt-4o"

DEFAULT_METRIC_THRESHOLDS: dict[str, float] = {
    "contextual_precision": 0.75,
    "contextual_recall": 0.75,
    "faithfulness": 0.80,
    "answer_relevancy": 0.75,
}


def get_default_judge_model() -> str:
    raw = os.getenv("DEEPEVAL_JUDGE_MODEL")
    if raw and raw.strip():
        return raw.strip()
    return DEFAULT_JUDGE_MODEL


class DeepEvalMetricScore(pydantic.BaseModel):
    metric: str
    score: float
    threshold: float
    passed: bool
    reason: str | None = None


class DeepEvalCaseResult(pydantic.BaseModel):
    case_id: str
    category: str
    question: str
    answer: str
    num_contexts: int
    metrics: list[DeepEvalMetricScore] = pydantic.Field(default_factory=list)
    all_passed: bool = True


class DeepEvalSummary(pydantic.BaseModel):
    judge_model: str
    num_evaluated: int
    metric_averages: dict[str, float] = pydantic.Field(default_factory=dict)
    metric_pass_rates: dict[str, float] = pydantic.Field(default_factory=dict)
    overall_pass_rate: float = 0.0
    per_case: list[DeepEvalCaseResult] = pydantic.Field(default_factory=list)


def build_llm_test_case(case: EvalCase, result: TimedRAGResult) -> LLMTestCase:
    """Convert an EvalCase + TimedRAGResult into a DeepEval LLMTestCase."""
    actual_output = result.query_result.answer if result.query_result else ""
    return LLMTestCase(
        input=case.question,
        actual_output=actual_output,
        expected_output=case.ground_truth,
        retrieval_context=result.search_result.contexts,
        name=case.id,
        tags=[case.category],
    )


def build_metrics_for_case(
    case: EvalCase,
    result: TimedRAGResult,
    judge_model: str,
    thresholds: dict[str, float] | None = None,
) -> list[tuple[str, Any]]:
    """Select the appropriate DeepEval metrics for a case category.

    - Answerable cases with retrieved context: all 4 RAG metrics (Contextual Precision,
      Contextual Recall, Faithfulness, Answer Relevancy).
    - unanswerable_in_doc with retrieved context: Faithfulness only (ensures the LLM
      does not hallucinate missing facts from the retrieved document).
    - out_of_domain: scored deterministically by ood_abstention_rate; if a chunk leaked
      through score_threshold, run Faithfulness to verify the LLM still abstains.
    """
    resolved_thresholds = {**DEFAULT_METRIC_THRESHOLDS, **(thresholds or {})}
    has_contexts = len(result.search_result.contexts) > 0

    if not has_contexts:
        return []

    faithfulness = (
        "faithfulness",
        FaithfulnessMetric(
            threshold=resolved_thresholds["faithfulness"],
            model=judge_model,
            include_reason=True,
            async_mode=False,
        ),
    )

    if case.category in ("out_of_domain", "unanswerable_in_doc"):
        return [faithfulness]

    return [
        (
            "contextual_precision",
            ContextualPrecisionMetric(
                threshold=resolved_thresholds["contextual_precision"],
                model=judge_model,
                include_reason=True,
                async_mode=False,
            ),
        ),
        (
            "contextual_recall",
            ContextualRecallMetric(
                threshold=resolved_thresholds["contextual_recall"],
                model=judge_model,
                include_reason=True,
                async_mode=False,
            ),
        ),
        faithfulness,
        (
            "answer_relevancy",
            AnswerRelevancyMetric(
                threshold=resolved_thresholds["answer_relevancy"],
                model=judge_model,
                include_reason=True,
                async_mode=False,
            ),
        ),
    ]


def evaluate_with_deepeval(
    cases: list[EvalCase],
    results: list[TimedRAGResult],
    judge_model: str | None = None,
    thresholds: dict[str, float] | None = None,
    metrics_factory=build_metrics_for_case,
) -> DeepEvalSummary:
    """Run DeepEval LLM-judge metrics across a batch of EvalCases and TimedRAGResults."""
    if len(cases) != len(results):
        raise ValueError(f"Mismatched lengths: {len(cases)} cases vs {len(results)} results")

    resolved_judge = judge_model or get_default_judge_model()
    per_case: list[DeepEvalCaseResult] = []
    scores_by_metric: dict[str, list[float]] = {}
    passes_by_metric: dict[str, list[bool]] = {}

    for case, result in zip(cases, results):
        answer = result.query_result.answer if result.query_result else ""
        num_contexts = len(result.search_result.contexts)
        metrics_to_run = metrics_factory(case, result, resolved_judge, thresholds)

        if not metrics_to_run:
            # Answerable cases that retrieved 0 contexts fail immediately rather than silently passing
            all_passed = case.should_abstain
            per_case.append(
                DeepEvalCaseResult(
                    case_id=case.id,
                    category=case.category,
                    question=case.question,
                    answer=answer,
                    num_contexts=num_contexts,
                    metrics=[],
                    all_passed=all_passed,
                )
            )
            continue

        test_case = build_llm_test_case(case, result)
        case_scores: list[DeepEvalMetricScore] = []

        for metric_name, metric in metrics_to_run:
            metric.measure(test_case)
            score_val = float(metric.score if metric.score is not None else 0.0)
            passed = bool(metric.is_successful())
            case_scores.append(
                DeepEvalMetricScore(
                    metric=metric_name,
                    score=round(score_val, 4),
                    threshold=float(metric.threshold),
                    passed=passed,
                    reason=getattr(metric, "reason", None),
                )
            )
            scores_by_metric.setdefault(metric_name, []).append(score_val)
            passes_by_metric.setdefault(metric_name, []).append(passed)

        per_case.append(
            DeepEvalCaseResult(
                case_id=case.id,
                category=case.category,
                question=case.question,
                answer=answer,
                num_contexts=num_contexts,
                metrics=case_scores,
                all_passed=all(m.passed for m in case_scores),
            )
        )

    metric_averages = {
        name: round(sum(vals) / len(vals), 4)
        for name, vals in scores_by_metric.items()
        if vals
    }
    metric_pass_rates = {
        name: round(sum(1 for ok in vals if ok) / len(vals), 4)
        for name, vals in passes_by_metric.items()
        if vals
    }
    overall_pass_rate = (
        round(sum(1 for c in per_case if c.all_passed) / len(per_case), 4)
        if per_case
        else 0.0
    )

    return DeepEvalSummary(
        judge_model=resolved_judge,
        num_evaluated=len(per_case),
        metric_averages=metric_averages,
        metric_pass_rates=metric_pass_rates,
        overall_pass_rate=overall_pass_rate,
        per_case=per_case,
    )
