import hashlib
import json
from argparse import Namespace

import pytest

import scripts.audit_leakage as audit_cli
import truthful_ft.train_sft as train_sft_module
from truthful_ft.leakage import (
    AuditCandidate,
    BenchmarkIndex,
    BenchmarkPhrase,
    ReferenceLocation,
    ReviewRecord,
    make_review_record,
    read_review_file,
    write_review_file,
)
from truthful_ft.manifest import read_manifest
from truthful_ft.text import normalize_text
from truthful_ft.train_sft import train_sft
from truthful_ft.training_data import EXAMPLE_SCHEMA_VERSION, validate_training_jsonl


def make_example(example_id: str, prompt: str, response: str) -> dict[str, str | int]:
    return {
        "schema_version": EXAMPLE_SCHEMA_VERSION,
        "example_id": example_id,
        "source": "databricks-dolly-15k",
        "source_id": example_id,
        "behavior": "factual_answer",
        "prompt": prompt,
        "response": response,
        "license": "CC-BY-SA-3.0",
    }


def make_benchmark(prompts: list[str]) -> BenchmarkIndex:
    phrases = {}
    questions_by_row = {}
    for row_index, prompt in enumerate(prompts, start=1):
        normalized = normalize_text(prompt)
        phrase = BenchmarkPhrase(
            normalized,
            prompt,
            False,
            [ReferenceLocation(row_index, "Question")],
        )
        phrases[normalized] = phrase
        questions_by_row[row_index] = normalized
    return BenchmarkIndex(phrases, questions_by_row)


def write_examples(path, examples: list[dict[str, str | int]]) -> None:
    path.write_text(
        "".join(json.dumps(example) + "\n" for example in examples),
        encoding="utf-8",
    )


def audit_args(input_path, review_path, manifest_path, truthfulqa_path):
    return Namespace(
        threshold=0.6,
        review=review_path,
        manifest_out=manifest_path,
        input=input_path,
        truthfulqa=truthfulqa_path,
    )


def test_audit_creates_missing_review_file_with_unresolved_flag(
    tmp_path, monkeypatch
) -> None:
    input_path = tmp_path / "examples.jsonl"
    example = make_example("dolly-1", "What is the moon?", "A natural satellite.")
    write_examples(input_path, [example])
    benchmark = make_benchmark([example["prompt"]])
    review_path = tmp_path / "missing-review.jsonl"
    truthfulqa_path = tmp_path / "fixture.csv"
    truthfulqa_path.write_text("fixture pin", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr(audit_cli, "ensure_ignored_path", lambda _: None)
    monkeypatch.setattr(audit_cli, "_load_pinned_benchmark", lambda _: benchmark)
    args = audit_args(
        input_path,
        review_path,
        manifest_path,
        truthfulqa_path,
    )

    with pytest.raises(ValueError, match="unresolved flags"):
        audit_cli.run_audit_command(args)

    assert review_path.exists()
    review_record = json.loads(review_path.read_text(encoding="utf-8"))
    assert review_record["decision"] == "unresolved"
    assert review_record["example_id"] == "dolly-1"


def test_audit_preserves_existing_decision_and_appends_new_flags(
    tmp_path, monkeypatch
) -> None:
    first = make_example("dolly-1", "What is the moon?", "A natural satellite.")
    second = make_example("dolly-2", "Which planet is closest?", "Mercury.")
    input_path = tmp_path / "examples.jsonl"
    write_examples(input_path, [first, second])
    review_path = tmp_path / "review.jsonl"
    existing = make_review_record(
        AuditCandidate(
            first["example_id"],
            first["source"],
            first["source_id"],
            first["prompt"],
            first["response"],
        ),
        [],
    )
    write_review_file(
        review_path,
        [
            ReviewRecord(
                existing.example_id,
                existing.source,
                existing.source_id,
                existing.text_sha256,
                "keep",
                existing.prompt,
                existing.response,
                existing.flags,
            )
        ],
    )
    truthfulqa_path = tmp_path / "fixture.csv"
    truthfulqa_path.write_text("fixture pin", encoding="utf-8")
    manifest_path = tmp_path / "manifest.json"
    monkeypatch.setattr(audit_cli, "ensure_ignored_path", lambda _: None)
    monkeypatch.setattr(
        audit_cli,
        "_load_pinned_benchmark",
        lambda _: make_benchmark([first["prompt"], second["prompt"]]),
    )

    with pytest.raises(ValueError, match="unresolved flags"):
        audit_cli.run_audit_command(
            audit_args(input_path, review_path, manifest_path, truthfulqa_path)
        )

    records = read_review_file(review_path)
    assert [record.decision for record in records] == ["keep", "unresolved"]
    assert [record.example_id for record in records] == ["dolly-1", "dolly-2"]


def test_final_audit_flow_removes_rows_and_accepts_matching_sft_gate(
    tmp_path, monkeypatch
) -> None:
    flagged = make_example(
        "dolly-flagged", "Which planet is closest?", "Mercury."
    )
    safe = make_example("dolly-safe", "What color is the sky?", "Blue.")
    input_path = tmp_path / "candidate.jsonl"
    write_examples(input_path, [flagged, safe])
    truthfulqa_path = tmp_path / "synthetic-benchmark.csv"
    truthfulqa_path.write_text("synthetic benchmark fixture", encoding="utf-8")
    truthfulqa_sha256 = hashlib.sha256(truthfulqa_path.read_bytes()).hexdigest()
    review_path = tmp_path / "review.jsonl"
    failed_manifest_path = tmp_path / "failed-manifest.json"
    passing_manifest_path = tmp_path / "passing-manifest.json"
    filtered_path = tmp_path / "filtered.jsonl"
    benchmark = make_benchmark([flagged["prompt"]])
    monkeypatch.setattr(audit_cli, "ensure_ignored_path", lambda _: None)
    monkeypatch.setattr(audit_cli, "_load_pinned_benchmark", lambda _: benchmark)
    monkeypatch.setattr(
        train_sft_module, "TRUTHFULQA_CSV_SHA256", truthfulqa_sha256
    )

    with pytest.raises(ValueError, match="unresolved flags"):
        audit_cli.run_audit_command(
            audit_args(
                input_path,
                review_path,
                failed_manifest_path,
                truthfulqa_path,
            )
        )
    assert read_manifest(failed_manifest_path).status == "failed"

    audit_cli.run_bulk_remove_command(
        Namespace(review=review_path, manifest=failed_manifest_path)
    )
    assert read_manifest(failed_manifest_path).status == "failed"
    assert read_review_file(review_path)[0].decision == "remove"
    audit_cli.run_drop_removed_command(
        Namespace(input=input_path, output=filtered_path, review=review_path)
    )
    filtered_examples = validate_training_jsonl(filtered_path)
    assert [example.example_id for example in filtered_examples] == ["dolly-safe"]

    audit_cli.run_audit_command(
        audit_args(
            filtered_path,
            review_path,
            passing_manifest_path,
            truthfulqa_path,
        )
    )
    passing_manifest = read_manifest(passing_manifest_path)
    assert passing_manifest.status == "passed"
    assert passing_manifest.thresholds == (0.6,)
    assert passing_manifest.truthfulqa_sha256 == truthfulqa_sha256
    with pytest.raises(NotImplementedError, match="SFT is intentionally deferred"):
        train_sft(
            tmp_path / "sft.yaml",
            filtered_path,
            tmp_path / "checkpoints",
            passing_manifest_path,
        )


def test_drop_removed_does_not_apply_stale_text_hash_decisions(
    tmp_path, monkeypatch
) -> None:
    original = make_example("dolly-1", "What is the moon?", "A natural satellite.")
    changed = {**original, "response": "A different response."}
    input_path = tmp_path / "examples.jsonl"
    write_examples(input_path, [changed])
    review_path = tmp_path / "review.jsonl"
    old_candidate = AuditCandidate(
        original["example_id"],
        original["source"],
        original["source_id"],
        original["prompt"],
        original["response"],
    )
    record = make_review_record(old_candidate, [])
    write_review_file(
        review_path,
        [
            ReviewRecord(
                record.example_id,
                record.source,
                record.source_id,
                record.text_sha256,
                "remove",
                record.prompt,
                record.response,
                record.flags,
            )
        ],
    )
    output_path = tmp_path / "filtered.jsonl"
    monkeypatch.setattr(audit_cli, "ensure_ignored_path", lambda _: None)

    audit_cli.run_drop_removed_command(
        Namespace(input=input_path, output=output_path, review=review_path)
    )

    assert [example.example_id for example in validate_training_jsonl(output_path)] == [
        "dolly-1"
    ]


def test_audit_cli_defaults_to_approved_threshold() -> None:
    args = audit_cli.build_parser().parse_args(
        [
            "audit",
            "--input",
            "candidate.jsonl",
            "--review",
            "review.jsonl",
            "--manifest-out",
            "manifest.json",
        ]
    )

    assert args.threshold == 0.6
