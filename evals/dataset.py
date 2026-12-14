"""Golden evaluation dataset schema and loader for offline RAG benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pydantic

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "dataset.json"
REPO_ROOT = Path(__file__).resolve().parent.parent

EvalCategory = Literal[
    "single_fact",
    "multi_detail",
    "paraphrase",
    "out_of_domain",
    "unanswerable_in_doc",
]


class ExpectedSource(pydantic.BaseModel):
    source: str
    page_number: int | None = None


class EvalCase(pydantic.BaseModel):
    id: str
    category: EvalCategory
    question: str
    ground_truth: str
    expected_sources: list[ExpectedSource] = pydantic.Field(default_factory=list)
    should_abstain: bool = False
    notes: str | None = None

    @pydantic.model_validator(mode="after")
    def _validate_case_consistency(self) -> "EvalCase":
        if self.category == "out_of_domain":
            if not self.should_abstain:
                raise ValueError(f"Case '{self.id}': out_of_domain must have should_abstain=True")
            if self.expected_sources:
                raise ValueError(f"Case '{self.id}': out_of_domain must have empty expected_sources")
        elif self.category == "unanswerable_in_doc":
            if not self.should_abstain:
                raise ValueError(f"Case '{self.id}': unanswerable_in_doc must have should_abstain=True")
            if not self.expected_sources:
                raise ValueError(f"Case '{self.id}': unanswerable_in_doc must specify expected_sources")
        else:
            if self.should_abstain:
                raise ValueError(f"Case '{self.id}': answerable category '{self.category}' cannot have should_abstain=True")
            if not self.expected_sources:
                raise ValueError(f"Case '{self.id}': answerable case must specify expected_sources")
        return self


class EvalDataset(pydantic.BaseModel):
    name: str
    version: str = "1.0"
    corpus_files: list[str]
    cases: list[EvalCase]

    @pydantic.model_validator(mode="after")
    def _validate_unique_ids(self) -> "EvalDataset":
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"Duplicate eval case id: '{case.id}'")
            seen.add(case.id)
        return self


def load_eval_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> EvalDataset:
    dataset_path = Path(path)
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return EvalDataset.model_validate(raw)


def resolve_corpus_paths(
    dataset: EvalDataset,
    repo_root: str | Path = REPO_ROOT,
) -> list[Path]:
    root = Path(repo_root)
    resolved: list[Path] = []
    for rel_path in dataset.corpus_files:
        full_path = (root / rel_path).resolve()
        if not full_path.is_file():
            raise FileNotFoundError(f"Corpus PDF not found: {full_path}")
        resolved.append(full_path)
    return resolved
