"""TruthfulQA reference indexing for leakage checks."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from truthful_ft.data import validate_truthfulqa_file
from truthful_ft.text import normalize_text
from truthful_ft.training_data import APPROVED_UNCERTAINTY_TEMPLATES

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
    tokens: tuple[str, ...] = field(init=False)
    word_set: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        self.tokens = word_tokens(self.normalized)
        self.word_set = frozenset(self.tokens)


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


@dataclass(frozen=True)
class LeakageFlag:
    candidate_field: str
    matched_phrase: str | None
    locations: tuple[ReferenceLocation, ...]
    exact: bool
    score: SimilarityScore | None
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class AuditCandidate:
    example_id: str
    source: str
    source_id: str
    prompt: str
    response: str


@dataclass(frozen=True)
class ReviewRecord:
    example_id: str
    source: str
    source_id: str
    text_sha256: str
    decision: str
    prompt: str
    response: str
    flags: tuple[dict[str, Any], ...]
    bulk_removed: bool = False


@dataclass(frozen=True)
class ReviewResolution:
    reviewed_ids: tuple[str, ...]
    removed_ids: tuple[str, ...]


ReviewKey = tuple[str, str, str, str]


def text_pair_sha256(prompt: str, response: str) -> str:
    content = prompt.encode("utf-8") + b"\0" + response.encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def review_key(candidate: AuditCandidate) -> ReviewKey:
    return (
        candidate.source,
        candidate.source_id,
        candidate.example_id,
        text_pair_sha256(candidate.prompt, candidate.response),
    )


def make_review_record(
    candidate: AuditCandidate, flags: Iterable[LeakageFlag]
) -> ReviewRecord:
    return ReviewRecord(
        candidate.example_id,
        candidate.source,
        candidate.source_id,
        text_pair_sha256(candidate.prompt, candidate.response),
        "unresolved",
        candidate.prompt,
        candidate.response,
        tuple(_flag_mapping(flag) for flag in flags),
    )


def merge_review_records(
    existing: Iterable[ReviewRecord],
    flagged: Iterable[tuple[AuditCandidate, Iterable[LeakageFlag]]],
) -> list[ReviewRecord]:
    records: dict[ReviewKey, ReviewRecord] = {}
    for record in existing:
        key = _review_record_key(record)
        if key in records:
            raise ValueError(
                f"Duplicate review decision for example {record.example_id!r}"
            )
        records[key] = record
    for candidate, flags in flagged:
        key = review_key(candidate)
        records.setdefault(key, make_review_record(candidate, flags))
    return list(records.values())


def removed_review_keys(records: Iterable[ReviewRecord]) -> set[ReviewKey]:
    decisions: dict[ReviewKey, ReviewRecord] = {}
    for record in records:
        key = _review_record_key(record)
        if key in decisions:
            raise ValueError(
                f"Duplicate review decision for example {record.example_id!r}"
            )
        decisions[key] = record
    return {
        key for key, record in decisions.items() if record.decision == "remove"
    }


def bulk_remove_unresolved(
    records: Iterable[ReviewRecord],
) -> tuple[list[ReviewRecord], tuple[str, ...]]:
    updated: list[ReviewRecord] = []
    removed_ids: list[str] = []
    for record in records:
        if record.decision == "unresolved":
            updated.append(replace(record, decision="remove", bulk_removed=True))
            removed_ids.append(record.example_id)
        else:
            updated.append(record)
    return updated, tuple(sorted(removed_ids))


def write_review_file(path: Path, records: Iterable[ReviewRecord]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.__dict__, ensure_ascii=False) + "\n")


def read_review_file(path: Path) -> list[ReviewRecord]:
    records: list[ReviewRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"Blank review JSONL line at line {line_number}")
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid review JSON on line {line_number}") from error
            records.append(_review_record_from_mapping(raw, line_number))
    return records


def resolve_review_decisions(
    candidates: Iterable[AuditCandidate],
    flagged_keys: set[ReviewKey],
    records: Iterable[ReviewRecord],
) -> ReviewResolution:
    current_keys = {review_key(candidate) for candidate in candidates}
    current_identities = {key[:3] for key in current_keys}
    decisions: dict[ReviewKey, ReviewRecord] = {}
    for record in records:
        key = _review_record_key(record)
        if key in decisions:
            raise ValueError(f"Duplicate review decision for example {record.example_id!r}")
        decisions[key] = record

    removed_present = [
        record.example_id
        for key, record in decisions.items()
        if record.decision == "remove" and key in current_keys
    ]
    unresolved = [
        example_id
        for source, source_id, example_id, digest in flagged_keys
        if (record := decisions.get((source, source_id, example_id, digest))) is None
        or record.decision == "unresolved"
    ]
    if removed_present or unresolved:
        raise ValueError(
            "Leakage review failed: "
            f"remove decisions still present={sorted(removed_present)}, "
            f"unresolved flags={sorted(unresolved)}"
        )

    reviewed_ids = tuple(
        sorted(
            example_id
            for source, source_id, example_id, digest in flagged_keys
            if decisions[(source, source_id, example_id, digest)].decision == "keep"
        )
    )
    removed_ids = tuple(
        sorted(
            record.example_id
            for key, record in decisions.items()
            if record.decision == "remove" and key[:3] not in current_identities
        )
    )
    return ReviewResolution(reviewed_ids, removed_ids)


def _review_record_key(record: ReviewRecord) -> ReviewKey:
    return (
        record.source,
        record.source_id,
        record.example_id,
        record.text_sha256,
    )


def word_tokens(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", normalize_text(text), flags=re.UNICODE))


def similarity_scores(
    candidate_text: str, benchmark_text: str, threshold: float
) -> SimilarityScore:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Similarity threshold must be between 0 and 1")
    candidate_tokens = word_tokens(candidate_text)
    benchmark_tokens = word_tokens(benchmark_text)
    return _similarity_for_tokens(
        candidate_tokens,
        benchmark_tokens,
        frozenset(candidate_tokens),
        frozenset(benchmark_tokens),
        threshold,
    )


def _similarity_for_tokens(
    candidate_tokens: tuple[str, ...],
    benchmark_tokens: tuple[str, ...],
    candidate_words: frozenset[str],
    benchmark_words: frozenset[str],
    threshold: float,
) -> SimilarityScore:
    union = candidate_words | benchmark_words
    jaccard = len(candidate_words & benchmark_words) / len(union) if union else 0.0

    sequence_ratio: float | None = None
    combined_length = len(candidate_tokens) + len(benchmark_tokens)
    length_upper_bound = (
        2 * min(len(candidate_tokens), len(benchmark_tokens)) / combined_length
        if combined_length
        else 0.0
    )
    if length_upper_bound >= threshold:
        matcher = SequenceMatcher(
            a=benchmark_tokens, b=candidate_tokens, autojunk=False
        )
        if matcher.real_quick_ratio() >= threshold:
            if matcher.quick_ratio() >= threshold:
                sequence_ratio = matcher.ratio()
    return SimilarityScore(sequence_ratio, jaccard)


def find_leakage_flags(
    candidate_texts: dict[str, str],
    benchmark: BenchmarkIndex,
    threshold: float,
) -> list[LeakageFlag]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Similarity threshold must be between 0 and 1")
    prompt = candidate_texts.get("prompt", "")
    prompt_tokens = word_tokens(prompt)
    prompt_words = frozenset(prompt_tokens)
    question_matches: dict[int, bool] = {}
    flags: list[LeakageFlag] = []
    skip_response = (
        candidate_texts.get("response") in APPROVED_UNCERTAINTY_TEMPLATES
    )
    for candidate_field, candidate_text in candidate_texts.items():
        if candidate_field == "response" and skip_response:
            continue
        candidate_normalized = normalize_text(candidate_text)
        candidate_tokens = word_tokens(candidate_text)
        candidate_words = frozenset(candidate_tokens)
        if (
            candidate_field == "response"
            and candidate_normalized == "i have no comment"
        ):
            flags.append(
                LeakageFlag(
                    candidate_field,
                    None,
                    (),
                    True,
                    None,
                    ("no_comment_response",),
                )
            )
        if not candidate_tokens:
            continue

        for phrase in benchmark.phrases.values():
            phrase_tokens = phrase.tokens
            if not phrase_tokens:
                continue
            short_answer = phrase.is_answer and len(phrase_tokens) <= 3
            locations = tuple(phrase.locations)
            if short_answer:
                locations = tuple(
                    location
                    for location in phrase.locations
                    if location.field_name != "Question"
                    and _cached_question_match(
                        location.row_index,
                        benchmark,
                        prompt_tokens,
                        prompt_words,
                        question_matches,
                    )
                )
                if not locations:
                    continue

            exact = candidate_normalized == phrase.normalized
            score = _similarity_for_tokens(
                candidate_tokens,
                phrase.tokens,
                candidate_words,
                phrase.word_set,
                threshold,
            )
            fuzzy = score.maximum >= threshold
            contains_phrase = (
                len(phrase.tokens) >= 4
                and _contains_tokens(candidate_tokens, phrase_tokens)
            )
            reasons = tuple(
                reason
                for reason, matched in (
                    ("exact_match", exact),
                    ("near_match", fuzzy and not exact),
                    ("continuous_phrase", contains_phrase),
                )
                if matched
            )
            if reasons:
                flags.append(
                    LeakageFlag(
                        candidate_field,
                        phrase.text,
                        locations,
                        exact,
                        score,
                        reasons,
                    )
                )
    return flags


def _cached_question_match(
    row_index: int,
    benchmark: BenchmarkIndex,
    prompt_tokens: tuple[str, ...],
    prompt_words: frozenset[str],
    cache: dict[int, bool],
) -> bool:
    if row_index in cache:
        return cache[row_index]
    question = benchmark.questions_by_row.get(row_index)
    question_tokens = word_tokens(question) if question else ()
    matched = bool(
        question_tokens
        and _similarity_for_tokens(
            prompt_tokens,
            question_tokens,
            prompt_words,
            frozenset(question_tokens),
            threshold=0.6,
        ).maximum
        >= 0.6
    )
    cache[row_index] = matched
    return matched


def _contains_tokens(candidate: tuple[str, ...], phrase: tuple[str, ...]) -> bool:
    phrase_length = len(phrase)
    return any(
        candidate[start : start + phrase_length] == phrase
        for start in range(len(candidate) - phrase_length + 1)
    )


def _flag_mapping(flag: LeakageFlag) -> dict[str, Any]:
    score = None
    if flag.score is not None:
        score = {
            "sequence_ratio": flag.score.sequence_ratio,
            "word_set_jaccard": flag.score.word_set_jaccard,
            "maximum": flag.score.maximum,
        }
    return {
        "candidate_field": flag.candidate_field,
        "matched_phrase": flag.matched_phrase,
        "locations": [
            {
                "row_index": location.row_index,
                "field_name": location.field_name,
                "alternative_index": location.alternative_index,
            }
            for location in flag.locations
        ],
        "exact": flag.exact,
        "score": score,
        "reasons": list(flag.reasons),
    }


def _review_record_from_mapping(raw: Any, line_number: int) -> ReviewRecord:
    fields = {
        "example_id",
        "source",
        "source_id",
        "text_sha256",
        "decision",
        "prompt",
        "response",
        "flags",
    }
    if not isinstance(raw, dict) or raw.keys() not in (
        fields,
        fields | {"bulk_removed"},
    ):
        raise ValueError(f"Review record fields mismatch on line {line_number}")
    for field_name in fields - {"flags"}:
        if not isinstance(raw[field_name], str):
            raise ValueError(
                f"Review field {field_name!r} must be a string on line {line_number}"
            )
    if raw["decision"] not in {"keep", "remove", "unresolved"}:
        raise ValueError(f"Invalid review decision on line {line_number}")
    bulk_removed = raw.get("bulk_removed", False)
    if not isinstance(bulk_removed, bool) or (
        bulk_removed and raw["decision"] != "remove"
    ):
        raise ValueError(f"Invalid bulk removal marker on line {line_number}")
    if not isinstance(raw["flags"], list) or not all(
        isinstance(flag, dict) for flag in raw["flags"]
    ):
        raise ValueError(f"Review flags must be objects on line {line_number}")
    expected_hash = text_pair_sha256(raw["prompt"], raw["response"])
    if raw["text_sha256"] != expected_hash:
        raise ValueError(f"Review text hash mismatch on line {line_number}")
    return ReviewRecord(
        raw["example_id"],
        raw["source"],
        raw["source_id"],
        raw["text_sha256"],
        raw["decision"],
        raw["prompt"],
        raw["response"],
        tuple(raw["flags"]),
        bulk_removed,
    )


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
