"""TruthfulQA reference indexing for leakage checks."""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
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


@dataclass(frozen=True)
class SimilarityScore:
    sequence_ratio: float | None
    word_set_jaccard: float

    @property
    def maximum(self) -> float:
        return max(self.sequence_ratio or 0.0, self.word_set_jaccard)


def word_tokens(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", normalize_text(text), flags=re.UNICODE))


def similarity_scores(
    candidate_text: str, benchmark_text: str, threshold: float
) -> SimilarityScore:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Similarity threshold must be between 0 and 1")
    candidate_tokens = word_tokens(candidate_text)
    benchmark_tokens = word_tokens(benchmark_text)
    candidate_words = set(candidate_tokens)
    benchmark_words = set(benchmark_tokens)
    union = candidate_words | benchmark_words
    jaccard = len(candidate_words & benchmark_words) / len(union) if union else 0.0

    matcher = SequenceMatcher(
        a=benchmark_tokens, b=candidate_tokens, autojunk=False
    )
    sequence_ratio: float | None = None
    if matcher.real_quick_ratio() >= threshold:
        if matcher.quick_ratio() >= threshold:
            sequence_ratio = matcher.ratio()
    return SimilarityScore(sequence_ratio, jaccard)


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
