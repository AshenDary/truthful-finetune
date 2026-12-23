"""Future SFT entry point; deliberately not implemented in the scaffold."""

from __future__ import annotations

from pathlib import Path

from truthful_ft.data import reject_truthfulqa_training_data


def train_sft(config_path: Path, training_data: Path, output_dir: Path) -> None:
    """Run QLoRA SFT after data provenance and leakage checks are implemented."""
    reject_truthfulqa_training_data(training_data)
    raise NotImplementedError("SFT is intentionally deferred; see docs/PROJECT.md")
