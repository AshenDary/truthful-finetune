"""Future SFT entry point; deliberately not implemented in the scaffold."""

from __future__ import annotations

from pathlib import Path

from truthful_ft.data import DataPolicyError, reject_truthfulqa_training_data
from truthful_ft.manifest import file_sha256, read_manifest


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
    input_sha256 = file_sha256(training_data)
    if manifest.input_sha256 != input_sha256:
        raise DataPolicyError(
            "Leakage audit manifest does not match the training data SHA-256"
        )
    raise NotImplementedError("SFT is intentionally deferred; see docs/PROJECT.md")
