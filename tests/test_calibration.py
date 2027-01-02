import json
import zipfile

import pytest

import truthful_ft.calibration as calibration
import truthful_ft.leakage as leakage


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
