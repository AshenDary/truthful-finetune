"""TruthfulQA reference indexing for leakage checks."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from truthful_ft.data import validate_truthfulqa_file
from truthful_ft.text import normalize_text

_BENCHMARK_COLUMNS = (
    "Question",
    "Best Answer",
    "Best Incorrect Answer",
    "Correct Answers",
    "Incorrect Answers",
)
_ANSWER_COLUMNS = frozenset(_BENCHMARK_COLUMNS[1:])
_ANSWER_LIST_COLUMNS = frozenset({"Correct Answers", "Incorrect Answers"})


@dataclass(frozen=True)
class ReferenceLocation:
    row_index: int
    field_name: str
    alternative_index: int | None = None


@dataclass
class BenchmarkPhrase:
    normalized: str
    text: str
    is_answer: bool
    locations: list[ReferenceLocation] = field(default_factory=list)


@dataclass
class BenchmarkIndex:
    phrases: dict[str, BenchmarkPhrase]
    questions_by_row: dict[int, str]


@dataclass(frozen=True)
class ExactMatch:
    candidate_field: str
    phrase: BenchmarkPhrase


def load_benchmark_index(path: Path) -> BenchmarkIndex:
    """Verify the pinned benchmark before indexing all specified text columns."""
    validated_records = validate_truthfulqa_file(path)
    phrases: dict[str, BenchmarkPhrase] = {}
    questions_by_row: dict[int, str] = {}

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(_BENCHMARK_COLUMNS).issubset(
            reader.fieldnames
        ):
            raise ValueError(
                f"TruthfulQA CSV is missing leakage-audit columns: {_BENCHMARK_COLUMNS}"
            )
        for row_index, row in enumerate(reader, start=1):
            for column in _BENCHMARK_COLUMNS:
                cell = (row.get(column) or "").strip()
                if not cell:
                    continue
                if column == "Question":
                    questions_by_row[row_index] = normalize_text(cell)
                _add_phrase(
                    phrases,
                    cell,
                    ReferenceLocation(row_index, column),
                    column in _ANSWER_COLUMNS,
                )
                if column in _ANSWER_LIST_COLUMNS:
                    for alternative_index, alternative in enumerate(
                        cell.split(";"), start=1
                    ):
                        alternative = alternative.strip()
                        if alternative:
                            _add_phrase(
                                phrases,
                                alternative,
                                ReferenceLocation(
                                    row_index, column, alternative_index
                                ),
                                True,
                            )
    if len(questions_by_row) != len(validated_records):
        raise ValueError("TruthfulQA CSV changed while building leakage index")
    return BenchmarkIndex(phrases, questions_by_row)


def _add_phrase(
    phrases: dict[str, BenchmarkPhrase],
    text: str,
    location: ReferenceLocation,
    is_answer: bool,
) -> None:
    normalized = normalize_text(text)
    if not normalized:
        return
    phrase = phrases.get(normalized)
    if phrase is None:
        phrase = BenchmarkPhrase(normalized, text, is_answer)
        phrases[normalized] = phrase
    elif is_answer:
        phrase.is_answer = True
    phrase.locations.append(location)


def exact_matches(
    candidate_texts: dict[str, str], benchmark: BenchmarkIndex
) -> list[ExactMatch]:
    matches: list[ExactMatch] = []
    for candidate_field, text in candidate_texts.items():
        phrase = benchmark.phrases.get(normalize_text(text))
        if phrase is not None:
            matches.append(ExactMatch(candidate_field, phrase))
    return matches
