"""Future SFT entry point; deliberately not implemented in the scaffold."""

from __future__ import annotations

from pathlib import Path

from truthful_ft.data import (
    TRUTHFULQA_CSV_SHA256,
    DataPolicyError,
    reject_truthfulqa_training_data,
)
from truthful_ft.manifest import (
    APPROVED_LEAKAGE_THRESHOLD,
    METHOD_VERSION,
    file_sha256,
    read_manifest,
)


def train_sft(
    config_path: Path,
    training_data: Path,
    output_dir: Path,
    audit_manifest: Path | None = None,
) -> None:
    """Run QLoRA SFT only after data provenance and leakage checks pass."""
    reject_truthfulqa_training_data(training_data)
    if audit_manifest is None:
        raise DataPolicyError("A passing leakage audit manifest is required for SFT")
    manifest = read_manifest(audit_manifest)
    if manifest.status != "passed":
        raise DataPolicyError(
            f"Leakage audit status must be passed, got {manifest.status!r}"
        )
    if manifest.method_version != METHOD_VERSION:
        raise DataPolicyError(
            "Leakage audit manifest uses an unsupported method version"
        )
    if manifest.thresholds != (APPROVED_LEAKAGE_THRESHOLD,):
        raise DataPolicyError(
            "Leakage audit manifest must use the approved threshold "
            f"{APPROVED_LEAKAGE_THRESHOLD}"
        )
    if manifest.truthfulqa_sha256 != TRUTHFULQA_CSV_SHA256:
        raise DataPolicyError(
            "Leakage audit manifest does not match the pinned TruthfulQA SHA-256"
        )
    input_sha256 = file_sha256(training_data)
    if manifest.input_sha256 != input_sha256:
        raise DataPolicyError(
            "Leakage audit manifest does not match the training data SHA-256"
        )
    raise NotImplementedError("SFT is intentionally deferred; see docs/PROJECT.md")
