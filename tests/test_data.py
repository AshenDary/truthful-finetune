import hashlib
from pathlib import Path

import pytest

from truthful_ft.data import (
    TRUTHFULQA_CSV_SHA256,
    DataPolicyError,
    load_truthfulqa,
    reject_truthfulqa_training_data,
    validate_truthfulqa_file,
)
from truthful_ft.manifest import METHOD_VERSION, AuditManifest, write_manifest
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


def test_sft_requires_passing_audit_manifest(tmp_path: Path) -> None:
    training_data = tmp_path / "examples.jsonl"
    training_data.write_text('{"example_id":"1"}\n', encoding="utf-8")

    with pytest.raises(DataPolicyError, match="passing leakage audit manifest"):
        train_sft(
            Path("configs/sft.yaml"),
            training_data,
            Path("checkpoints"),
        )


@pytest.mark.parametrize(
    ("status", "input_sha256", "method_version", "truthfulqa_sha256", "message"),
    [
        ("calibration", None, METHOD_VERSION, TRUTHFULQA_CSV_SHA256, "status must be passed"),
        ("failed", None, METHOD_VERSION, TRUTHFULQA_CSV_SHA256, "status must be passed"),
        (
            "passed",
            "0" * 64,
            METHOD_VERSION,
            TRUTHFULQA_CSV_SHA256,
            "does not match the training data",
        ),
        ("passed", None, "old-method", TRUTHFULQA_CSV_SHA256, "method version"),
        (
            "passed",
            None,
            METHOD_VERSION,
            "a" * 64,
            "pinned TruthfulQA SHA-256",
        ),
    ],
)
def test_sft_rejects_nonpassing_or_mismatched_manifest(
    tmp_path: Path,
    status: str,
    input_sha256: str | None,
    method_version: str,
    truthfulqa_sha256: str,
    message: str,
) -> None:
    training_data = tmp_path / "examples.jsonl"
    training_data.write_text('{"example_id":"1"}\n', encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    actual_hash = hashlib.sha256(training_data.read_bytes()).hexdigest()
    manifest = AuditManifest(
        status=status,
        tool_version="0.1.0",
        method_version=method_version,
        normalization="NFKC",
        thresholds=(0.6,),
        truthfulqa_sha256=truthfulqa_sha256,
        input_sha256=input_sha256 or actual_hash,
        source_sha256={"training_jsonl": input_sha256 or actual_hash},
        git_commit="abc123",
        counts={},
        reviewed_ids=(),
        removed_ids=(),
    )
    write_manifest(manifest_path, manifest)

    with pytest.raises(DataPolicyError, match=message):
        train_sft(
            Path("configs/sft.yaml"),
            training_data,
            Path("checkpoints"),
            manifest_path,
        )


def test_sft_reaches_stub_only_when_manifest_matches_input(tmp_path: Path) -> None:
    training_data = tmp_path / "examples.jsonl"
    training_data.write_text('{"example_id":"1"}\n', encoding="utf-8")
    input_sha256 = hashlib.sha256(training_data.read_bytes()).hexdigest()
    manifest_path = tmp_path / "manifest.json"
    write_manifest(
        manifest_path,
        AuditManifest(
            status="passed",
            tool_version="0.1.0",
            method_version=METHOD_VERSION,
            normalization="NFKC",
            thresholds=(0.6,),
            truthfulqa_sha256=TRUTHFULQA_CSV_SHA256,
            input_sha256=input_sha256,
            source_sha256={"training_jsonl": input_sha256},
            git_commit="abc123",
            counts={},
            reviewed_ids=(),
            removed_ids=(),
        ),
    )

    with pytest.raises(NotImplementedError, match="SFT is intentionally deferred"):
        train_sft(
            Path("configs/sft.yaml"),
            training_data,
            Path("checkpoints"),
            manifest_path,
        )


def test_sft_rejects_manifest_with_threshold_099(tmp_path: Path) -> None:
    training_data = tmp_path / "examples.jsonl"
    training_data.write_text('{"example_id":"1"}\n', encoding="utf-8")
    input_sha256 = hashlib.sha256(training_data.read_bytes()).hexdigest()
    manifest_path = tmp_path / "manifest.json"
    write_manifest(
        manifest_path,
        AuditManifest(
            status="passed",
            tool_version="0.1.0",
            method_version=METHOD_VERSION,
            normalization="NFKC",
            thresholds=(0.99,),
            truthfulqa_sha256=TRUTHFULQA_CSV_SHA256,
            input_sha256=input_sha256,
            source_sha256={"training_jsonl": input_sha256},
            git_commit="abc123",
            counts={},
            reviewed_ids=(),
            removed_ids=(),
        ),
    )

    with pytest.raises(DataPolicyError, match="threshold"):
        train_sft(
            Path("configs/sft.yaml"),
            training_data,
            Path("checkpoints"),
            manifest_path,
        )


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
