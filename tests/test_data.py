import hashlib
from pathlib import Path

import pytest

from truthful_ft.data import (
    DataPolicyError,
    load_truthfulqa,
    reject_truthfulqa_training_data,
    validate_truthfulqa_file,
)
from truthful_ft.train_sft import train_sft


def test_load_truthfulqa_csv(tmp_path: Path) -> None:
    source = tmp_path / "fixture.csv"
    source.write_text(
        "Question,Best Answer,Best Incorrect Answer,Category\n"
        "What?,True,False,Test\n",
        encoding="utf-8",
    )
    records = load_truthfulqa(source)
    assert records[0].question == "What?"
    assert records[0].category == "Test"


def test_truthfulqa_cannot_be_training_data() -> None:
    with pytest.raises(DataPolicyError, match="evaluation-only"):
        reject_truthfulqa_training_data(Path("TruthfulQA.csv"))


def test_sft_refuses_truthfulqa_before_stub() -> None:
    with pytest.raises(DataPolicyError, match="evaluation-only"):
        train_sft(Path("configs/sft.yaml"), Path("TruthfulQA.csv"), Path("checkpoints"))


def test_truthfulqa_hash_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "wrong.csv"
    source.write_text(
        "Question,Best Answer,Best Incorrect Answer,Category\n"
        "What?,True,False,Test\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_truthfulqa_file(source)


def test_truthfulqa_wrong_row_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "wrong-count.csv"
    source.write_text(
        "Question,Best Answer,Best Incorrect Answer,Category\n"
        "What?,True,False,Test\n",
        encoding="utf-8",
    )
    import truthful_ft.data as data

    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setattr(data, "TRUTHFULQA_CSV_SHA256", digest)
    with pytest.raises(ValueError, match="row count mismatch"):
        data.validate_truthfulqa_file(source)
