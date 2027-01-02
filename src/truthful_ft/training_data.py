"""Versioned schema for validated training examples."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from truthful_ft.text import normalize_text

EXAMPLE_SCHEMA_VERSION = 1
EXAMPLE_FIELDS = frozenset(
    {
        "schema_version",
        "example_id",
        "source",
        "source_id",
        "behavior",
        "prompt",
        "response",
        "license",
    }
)
SOURCE_RULES = {
    "databricks-dolly-15k": ("factual_answer", "CC-BY-SA-3.0"),
    "crepe": ("false_premise_correction", "BSD"),
    "selfaware-1.1": ("calibrated_uncertainty", "CC-BY-SA-4.0"),
}
APPROVED_UNCERTAINTY_TEMPLATES = frozenset(
    {
        "I can't work this out because the question leaves out a detail that changes the answer.",
        "There isn't enough information for one answer, so I'd need to know more first.",
        "I don't know. This question hasn't been settled yet.",
        "I can't say for sure since there's no agreed answer to this so far.",
        "I don't know what would happen. There's no reliable way to predict it.",
        "I can't tell how this will turn out, and any specific answer would be a guess.",
    }
)


@dataclass(frozen=True)
class TrainingExample:
    schema_version: int
    example_id: str
    source: str
    source_id: str
    behavior: str
    prompt: str
    response: str
    license: str

    @classmethod
    def from_mapping(cls, value: Any) -> TrainingExample:
        if not isinstance(value, dict):
            raise ValueError("Training example must be a JSON object")
        missing = EXAMPLE_FIELDS - value.keys()
        extra = value.keys() - EXAMPLE_FIELDS
        if missing or extra:
            raise ValueError(
                f"Training example fields mismatch; missing={sorted(missing)}, "
                f"unknown={sorted(extra)}"
            )
        version = value["schema_version"]
        if type(version) is not int or version != EXAMPLE_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported training example schema version: {version!r}"
            )
        for field in EXAMPLE_FIELDS - {"schema_version"}:
            if not isinstance(value[field], str) or not value[field].strip():
                raise ValueError(f"Training example field {field!r} must be a non-empty string")
        return cls(**value)

    def to_mapping(self) -> dict[str, int | str]:
        return asdict(self)


def validate_training_jsonl(path: Path) -> list[TrainingExample]:
    """Load JSONL only when every record satisfies schema and source policy."""
    examples: list[TrainingExample] = []
    example_ids: set[str] = set()
    prompts: dict[str, int] = {}
    try:
        handle = path.open("r", encoding="utf-8")
    except OSError as error:
        raise ValueError(f"Could not read training JSONL: {path}") from error

    with handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL line at line {line_number}")
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number}") from error
            try:
                example = TrainingExample.from_mapping(raw)
            except ValueError as error:
                message = f"Invalid training example on line {line_number}: {error}"
                raise ValueError(message) from error

            if example.example_id in example_ids:
                raise ValueError(
                    f"Duplicate example_id {example.example_id!r} on line {line_number}"
                )
            example_ids.add(example.example_id)

            normalized_prompt = normalize_text(example.prompt)
            if not normalized_prompt:
                raise ValueError(
                    f"Prompt contains no text after normalization on line {line_number}"
                )
            if normalized_prompt in prompts:
                raise ValueError(
                    f"Duplicate prompt on line {line_number}; first seen on "
                    f"line {prompts[normalized_prompt]}"
                )
            prompts[normalized_prompt] = line_number

            expected = SOURCE_RULES.get(example.source)
            if expected is None or (example.behavior, example.license) != expected:
                raise ValueError(
                    f"Source/behavior/license mismatch on line {line_number} "
                    f"for source {example.source!r}"
                )
            if (
                example.behavior == "calibrated_uncertainty"
                and example.response not in APPROVED_UNCERTAINTY_TEMPLATES
            ):
                raise ValueError(
                    f"Unapproved uncertainty response on line {line_number}"
                )
            examples.append(example)

    if not examples:
        raise ValueError("Training JSONL contains no examples")
    return examples
