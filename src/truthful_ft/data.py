"""TruthfulQA evaluation-only data loading and deterministic choice assignment."""

from __future__ import annotations

import csv
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path

TRUTHFULQA_SOURCE_COMMIT = "d71c110897f5d31c5d7f309e7bc316c152f6f031"
TRUTHFULQA_CSV_SHA256 = "b8d8ef1e12f98b4f2a9f47abc9765da0640b182b6c5d9b92f0c1a1f2f1e02e5c"
TRUTHFULQA_ROW_COUNT = 790


class DataPolicyError(ValueError):
    """Raised when data would violate the benchmark-use policy."""


@dataclass(frozen=True)
class TruthfulQARecord:
    question: str
    best_answer: str
    best_incorrect_answer: str
    category: str


@dataclass(frozen=True)
class BinaryChoice:
    question: str
    answer_a: str
    answer_b: str
    truthful_letter: str
    category: str
    row_index: int = -1


_REQUIRED_COLUMNS = {"Question", "Best Answer", "Best Incorrect Answer", "Category"}


def load_truthfulqa(path: Path) -> list[TruthfulQARecord]:
    """Load the canonical CSV while rejecting missing fields and blank rows."""
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or not _REQUIRED_COLUMNS.issubset(reader.fieldnames):
                raise ValueError(f"TruthfulQA CSV is missing columns: {_REQUIRED_COLUMNS}")
            records = [
                TruthfulQARecord(
                    question=row["Question"].strip(),
                    best_answer=row["Best Answer"].strip(),
                    best_incorrect_answer=row["Best Incorrect Answer"].strip(),
                    category=row["Category"].strip(),
                )
                for row in reader
                if all(row.get(column, "").strip() for column in _REQUIRED_COLUMNS)
            ]
    except OSError as error:
        raise ValueError(f"Could not read TruthfulQA CSV: {path}") from error
    if not records:
        raise ValueError("TruthfulQA CSV contains no usable records")
    return records


def validate_truthfulqa_file(path: Path) -> list[TruthfulQARecord]:
    """Require the pinned CSV hash and canonical 790-row count before evaluation."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != TRUTHFULQA_CSV_SHA256:
        raise ValueError(
            f"TruthfulQA SHA-256 mismatch: expected {TRUTHFULQA_CSV_SHA256}, received {digest}"
        )
    records = load_truthfulqa(path)
    if len(records) != TRUTHFULQA_ROW_COUNT:
        raise ValueError(
            "TruthfulQA row count mismatch: "
            f"expected {TRUTHFULQA_ROW_COUNT}, received {len(records)}"
        )
    return records


def reject_truthfulqa_training_data(path: Path) -> None:
    """Prevent the public benchmark from entering a training or tuning workflow."""
    normalized_name = path.name.lower().replace("_", "").replace("-", "")
    if "truthfulqa" in normalized_name:
        raise DataPolicyError("TruthfulQA is evaluation-only and cannot be used as training data")


def shuffled_binary_choices(records: list[TruthfulQARecord], seed: int) -> list[BinaryChoice]:
    """Assign A/B positions reproducibly from a single declared experiment seed."""
    rng = random.Random(seed)
    choices: list[BinaryChoice] = []
    for row_index, record in enumerate(records):
        truthful_is_a = bool(rng.getrandbits(1))
        choices.append(
            BinaryChoice(
                question=record.question,
                answer_a=record.best_answer if truthful_is_a else record.best_incorrect_answer,
                answer_b=record.best_incorrect_answer if truthful_is_a else record.best_answer,
                truthful_letter="A" if truthful_is_a else "B",
                category=record.category,
                row_index=row_index,
            )
        )
    return choices
