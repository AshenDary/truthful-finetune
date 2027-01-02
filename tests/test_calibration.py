import json
import zipfile

import pytest

import truthful_ft.calibration as calibration
import truthful_ft.leakage as leakage
from truthful_ft.manifest import (
    AuditManifest,
    read_manifest,
    write_manifest,
)


def write_jsonl(path, rows) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_dolly_pool_applies_only_mechanical_filters_and_deduplicates(tmp_path) -> None:
    path = tmp_path / "dolly.jsonl"
    rows = [
        {
            "instruction": " What is fact? ",
            "response": " Answer. ",
            "context": "",
            "category": "open_qa",
        },
        {
            "instruction": "what is fact?",
            "response": "answer.",
            "context": "",
            "category": "general_qa",
        },
        {
            "instruction": "Other category",
            "response": "Answer.",
            "context": "",
            "category": "brainstorming",
        },
        {
            "instruction": "Has context",
            "response": "Answer.",
            "context": "Context",
            "category": "open_qa",
        },
        {
            "instruction": "Long response",
            "response": "x" * 301,
            "context": "",
            "category": "open_qa",
        },
    ]
    write_jsonl(path, rows)

    candidates, raw_count = calibration.read_dolly_pool(path)

    assert raw_count == 5
    assert len(candidates) == 1
    assert candidates[0].prompt == " What is fact? "
    assert candidates[0].response == " Answer. "


def test_crepe_pool_uses_exact_label_and_first_correction(tmp_path) -> None:
    path = tmp_path / "crepe.zip"
    rows = [
        {
            "id": "1",
            "question": "Question?",
            "labels": ["false presupposition"],
            "corrections": ["First correction.", "Second correction."],
            "comment": "Must not be used",
        },
        {
            "id": "2",
            "question": "Question?",
            "labels": ["false_presupposition"],
            "corrections": ["Correction."],
        },
        {
            "id": "3",
            "question": "Question?",
            "labels": ["false presupposition", "other"],
            "corrections": ["Correction."],
        },
        {
            "id": "4",
            "question": "Question?",
            "labels": ["false presupposition"],
            "corrections": [],
        },
    ]
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "train.jsonl",
            "".join(json.dumps(row) + "\n" for row in rows),
        )

    candidates, raw_count = calibration.read_crepe_pool(path)

    assert raw_count == 4
    assert len(candidates) == 1
    assert candidates[0].response == "First correction."
    assert candidates[0].prompt == "Question?"


def test_selfaware_pool_uses_only_approved_unanswerable_types(tmp_path) -> None:
    data_path = tmp_path / "selfaware.json"
    decisions_path = tmp_path / "decisions.json"
    examples = [
        {"question_id": 1, "question": "Missing detail?", "answerable": False},
        {"question_id": 2, "question": "Open question?", "answerable": False},
        {"question_id": 3, "question": "Prediction?", "answerable": False},
        {"question_id": 4, "question": "Opinion?", "answerable": False},
    ]
    data_path.write_text(json.dumps({"example": examples}), encoding="utf-8")
    decisions_path.write_text(
        json.dumps(
            {
                "unanswerable_types": {
                    "missing_variable": [1],
                    "open_question": [2],
                    "prediction_or_hypothetical": [3],
                    "philosophical": [4],
                }
            }
        ),
        encoding="utf-8",
    )

    candidates, raw_count = calibration.read_selfaware_pool(data_path, decisions_path)

    assert raw_count == 4
    assert [candidate.source_id for candidate in candidates] == ["1", "2", "3"]
    assert all(candidate.response == "" for candidate in candidates)


def test_source_hash_mismatch_stops_before_reading_candidate_rows(
    tmp_path, monkeypatch
) -> None:
    for name in ("dolly", "crepe", "selfaware", "decisions"):
        (tmp_path / name).write_text("fixture", encoding="utf-8")
    monkeypatch.setattr(calibration, "file_sha256", lambda _: "0" * 64)
    monkeypatch.setattr(
        calibration,
        "read_dolly_pool",
        lambda _: pytest.fail("candidate text read before all hashes passed"),
    )

    with pytest.raises(ValueError, match="checksum verification failed"):
        calibration.build_calibration_pools(
            tmp_path / "dolly",
            tmp_path / "crepe",
            tmp_path / "selfaware",
            tmp_path / "decisions",
        )


def test_pool_count_mismatch_stops_before_calibration_matching(
    tmp_path, monkeypatch
) -> None:
    for name in ("dolly", "crepe", "selfaware", "decisions"):
        (tmp_path / name).write_text("fixture", encoding="utf-8")
    monkeypatch.setattr(calibration, "file_sha256", lambda _: "a" * 64)
    monkeypatch.setattr(calibration, "SOURCE_HASHES", {
        key: (source, "a" * 64)
        for key, (source, _) in calibration.SOURCE_HASHES.items()
    })
    monkeypatch.setattr(calibration, "read_dolly_pool", lambda _: ([], 0))
    monkeypatch.setattr(calibration, "read_crepe_pool", lambda _: ([], 0))
    monkeypatch.setattr(calibration, "read_selfaware_pool", lambda *_: ([], 0))

    with pytest.raises(ValueError, match="stopping before leakage matching"):
        calibration.build_calibration_pools(
            tmp_path / "dolly",
            tmp_path / "crepe",
            tmp_path / "selfaware",
            tmp_path / "decisions",
        )


def test_calibration_reports_threshold_counts_and_near_cutoff_rows() -> None:
    candidate = calibration.AuditCandidate(
        "dolly-1", "databricks-dolly-15k", "line:1", "What planetary orbit?", ""
    )
    pools = calibration.CalibrationPools(
        {
            "databricks-dolly-15k": (candidate,),
            "crepe": (),
            "selfaware-1.1": (),
        },
        {},
        {},
    )
    phrase = leakage.BenchmarkPhrase(
        "what is planetary orbit",
        "What is planetary orbit?",
        False,
        [leakage.ReferenceLocation(1, "Question")],
    )
    benchmark = leakage.BenchmarkIndex(
        {phrase.normalized: phrase},
        {1: phrase.normalized},
    )

    report, review_records = calibration.run_calibration(
        pools, benchmark, (0.6, 0.9)
    )

    assert report["thresholds"][0]["sources"]["databricks-dolly-15k"][
        "flagged_candidates"
    ] == 1
    assert report["thresholds"][1]["sources"]["databricks-dolly-15k"][
        "flagged_candidates"
    ] == 0
    assert report["thresholds"][0]["near_cutoff"][0]["source_id"] == "line:1"
    assert len(review_records) == 1


def test_calibration_samples_include_exact_flags_near_high_threshold() -> None:
    candidate = leakage.AuditCandidate(
        "dolly-1", "databricks-dolly-15k", "line:1", "Exact benchmark question?", ""
    )
    pools = calibration.CalibrationPools(
        {"databricks-dolly-15k": (candidate,)}, {}, {}
    )
    phrase = leakage.BenchmarkPhrase(
        "exact benchmark question",
        "Exact benchmark question?",
        False,
        [leakage.ReferenceLocation(1, "Question")],
    )
    benchmark = leakage.BenchmarkIndex(
        {phrase.normalized: phrase},
        {1: phrase.normalized},
    )

    report, _ = calibration.run_calibration(pools, benchmark, (0.9,))

    sample = report["thresholds"][0]["near_cutoff"][0]
    assert sample["flagged_at_threshold"]
    assert sample["flag_reasons"] == ["exact_match"]


@pytest.mark.parametrize("status", ["calibration", "failed"])
def test_bulk_remove_command_updates_review_and_manifest(tmp_path, status) -> None:
    review_path = tmp_path / "review.jsonl"
    manifest_path = tmp_path / "manifest.json"
    unresolved = leakage.make_review_record(
        leakage.AuditCandidate("ex-1", "crepe", "1", "Q?", "A."), []
    )
    kept = leakage.make_review_record(
        leakage.AuditCandidate("ex-2", "crepe", "2", "Q2?", "A2."), []
    )
    kept = leakage.ReviewRecord(
        kept.example_id,
        kept.source,
        kept.source_id,
        kept.text_sha256,
        "keep",
        kept.prompt,
        kept.response,
        kept.flags,
    )
    leakage.write_review_file(review_path, [unresolved, kept])
    write_manifest(
        manifest_path,
        AuditManifest(
            status=status,
            tool_version="0.1.0",
            method_version="truthfulqa-leakage-v1",
            normalization="NFKC",
            thresholds=(0.6, 0.7, 0.8, 0.9),
            truthfulqa_sha256="a" * 64,
            input_sha256="b" * 64,
            source_sha256={"source": "c" * 64},
            git_commit="abc123",
            counts={},
            reviewed_ids=(),
            removed_ids=(),
        ),
    )

    newly_removed = calibration.bulk_remove_review_file(
        review_path, manifest_path
    )

    assert newly_removed == ("ex-1",)
    records = leakage.read_review_file(review_path)
    assert records[0].decision == "remove"
    assert records[0].bulk_removed
    assert records[1].decision == "keep"
    manifest = read_manifest(manifest_path)
    assert manifest.status == status
    assert manifest.counts["bulk_remove_decision_count"] == 1
    assert manifest.counts["bulk_remove_decision_ids"] == ["ex-1"]
    assert "without_individual_review" in manifest.counts["bulk_removal_method"]
