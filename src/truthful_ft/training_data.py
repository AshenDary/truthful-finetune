"""Versioned schema for validated training examples."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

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
