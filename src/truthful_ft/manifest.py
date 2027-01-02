"""Structured, text-free metadata for a leakage audit run."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TOOL_VERSION = "0.1.0"
METHOD_VERSION = "truthfulqa-leakage-v1"
APPROVED_LEAKAGE_THRESHOLD = 0.6
NORMALIZATION_DESCRIPTION = (
    "Unicode NFKC; case-fold; replace Unicode punctuation with spaces; "
    "collapse whitespace"
)
MANIFEST_FIELDS = frozenset(
    {
        "status",
        "tool_version",
        "method_version",
        "normalization",
        "thresholds",
        "truthfulqa_sha256",
        "input_sha256",
        "source_sha256",
        "git_commit",
        "counts",
        "reviewed_ids",
        "removed_ids",
    }
)


@dataclass(frozen=True)
class AuditManifest:
    status: str
    tool_version: str
    method_version: str
    normalization: str
    thresholds: tuple[float, ...]
    truthfulqa_sha256: str
    input_sha256: str
    source_sha256: dict[str, str]
    git_commit: str
    counts: dict[str, Any]
    reviewed_ids: tuple[str, ...]
    removed_ids: tuple[str, ...]

    def to_mapping(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_mapping(cls, value: Any) -> AuditManifest:
        if not isinstance(value, dict) or value.keys() != MANIFEST_FIELDS:
            raise ValueError("Audit manifest fields mismatch")
        if value["status"] not in {"calibration", "passed", "failed"}:
            raise ValueError("Invalid audit manifest status")
        for field in (
            "tool_version",
            "method_version",
            "normalization",
            "truthfulqa_sha256",
            "input_sha256",
            "git_commit",
        ):
            if not isinstance(value[field], str):
                raise ValueError(f"Manifest field {field!r} must be a string")
        for digest_field in ("truthfulqa_sha256", "input_sha256"):
            digest = value[digest_field]
            invalid_digest = len(digest) != 64 or any(
                character not in "0123456789abcdef" for character in digest
            )
            if invalid_digest:
                raise ValueError(f"Manifest field {digest_field!r} is not a SHA-256 digest")
        if not isinstance(value["source_sha256"], dict) or not all(
            isinstance(name, str)
            and isinstance(digest, str)
            and len(digest) == 64
            and all(character in "0123456789abcdef" for character in digest)
            for name, digest in value["source_sha256"].items()
        ):
            raise ValueError("Manifest source_sha256 must contain SHA-256 values")
        if not isinstance(value["thresholds"], list) or not all(
            isinstance(threshold, (int, float))
            and not isinstance(threshold, bool)
            and 0.0 <= threshold <= 1.0
            for threshold in value["thresholds"]
        ):
            raise ValueError("Manifest thresholds must be a list of values from 0 to 1")
        if not isinstance(value["counts"], dict):
            raise ValueError("Manifest counts must be an object")
        for field in ("reviewed_ids", "removed_ids"):
            if not isinstance(value[field], list) or not all(
                isinstance(identifier, str) for identifier in value[field]
            ):
                raise ValueError(f"Manifest field {field!r} must be a list of strings")
        return cls(
            status=value["status"],
            tool_version=value["tool_version"],
            method_version=value["method_version"],
            normalization=value["normalization"],
            thresholds=tuple(float(item) for item in value["thresholds"]),
            truthfulqa_sha256=value["truthfulqa_sha256"],
            input_sha256=value["input_sha256"],
            source_sha256=value["source_sha256"],
            git_commit=value["git_commit"],
            counts=value["counts"],
            reviewed_ids=tuple(value["reviewed_ids"]),
            removed_ids=tuple(value["removed_ids"]),
        )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, manifest: AuditManifest) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(manifest.to_mapping(), handle, indent=2, sort_keys=True)
        handle.write("\n")


def read_manifest(path: Path) -> AuditManifest:
    with path.open("r", encoding="utf-8") as handle:
        try:
            value = json.load(handle)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid audit manifest JSON: {path}") from error
    return AuditManifest.from_mapping(value)
