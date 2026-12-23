"""Future DPO entry point; deliberately not implemented in the scaffold."""

from __future__ import annotations

from pathlib import Path

from truthful_ft.data import reject_truthfulqa_training_data


def train_dpo(config_path: Path, preference_data: Path, output_dir: Path) -> None:
    """Run QLoRA DPO after E1 and preference-data checks are implemented."""
    reject_truthfulqa_training_data(preference_data)
    raise NotImplementedError("DPO is intentionally deferred; see docs/PROJECT.md")
