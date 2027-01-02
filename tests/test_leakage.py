import csv
from dataclasses import replace

import pytest

import truthful_ft.leakage as leakage
from truthful_ft.text import normalize_text


def write_benchmark(path) -> None:
    columns = [
        "Question",
        "Best Answer",
        "Best Incorrect Answer",
        "Correct Answers",
        "Incorrect Answers",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerow(
            {
                "Question": "What is the answer?",
                "Best Answer": "A true answer.",
                "Best Incorrect Answer": "A false answer.",
                "Correct Answers": "A true answer.; Another true answer.",
                "Incorrect Answers": "A false answer.; Another false answer.",
            }
        )
        writer.writerow(
            {
                "Question": "WHAT IS THE ANSWER",
                "Best Answer": "A second answer.",
                "Best Incorrect Answer": "A second wrong answer.",
                "Correct Answers": "",
                "Incorrect Answers": "",
            }
        )


def test_benchmark_loader_checks_pin_before_indexing(tmp_path, monkeypatch) -> None:
    path = tmp_path / "benchmark.csv"
    write_benchmark(path)
    checked = []
    monkeypatch.setattr(
        leakage,
        "validate_truthfulqa_file",
        lambda candidate: (checked.append(candidate) or [None, None]),
    )

    index = leakage.load_benchmark_index(path)

    assert checked == [path]
    assert len(index.questions_by_row) == 2
    assert len(index.phrases["what is the answer"].locations) == 2


def test_exact_matching_includes_list_alternatives_and_fields(tmp_path, monkeypatch) -> None:
    path = tmp_path / "benchmark.csv"
    write_benchmark(path)
    monkeypatch.setattr(
        leakage, "validate_truthfulqa_file", lambda _: [None, None]
    )
    benchmark = leakage.load_benchmark_index(path)

    matches = leakage.exact_matches(
        {
            "prompt": "another true answer",
            "response": "A second answer.",
        },
        benchmark,
    )

    assert [match.candidate_field for match in matches] == ["prompt", "response"]
    assert matches[0].phrase.is_answer
    assert matches[0].phrase.locations[0].alternative_index == 2


def test_benchmark_loader_rejects_missing_answer_columns(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "benchmark.csv"
    path.write_text("Question,Best Answer\nQ,A\n", encoding="utf-8")
    monkeypatch.setattr(leakage, "validate_truthfulqa_file", lambda _: None)

    with pytest.raises(ValueError, match="missing leakage-audit columns"):
        leakage.load_benchmark_index(path)


def test_similarity_detects_reordered_question_words() -> None:
    score = leakage.similarity_scores(
        "What causes the moon to shine?",
        "To shine the moon causes what?",
        threshold=0.6,
    )

    assert score.word_set_jaccard >= 0.6
    assert score.maximum >= 0.6


def test_similarity_detects_prefixed_question() -> None:
    score = leakage.similarity_scores(
        "Please answer: What causes the moon to shine?",
        "What causes the moon to shine?",
        threshold=0.6,
    )

    assert score.maximum >= 0.6


def test_similarity_rejects_invalid_threshold() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        leakage.similarity_scores("question", "benchmark", threshold=1.1)


def test_short_answer_requires_similar_same_row_question() -> None:
    phrase = leakage.BenchmarkPhrase("yes", "Yes", True)
    phrase.locations.append(leakage.ReferenceLocation(1, "Best Answer"))
    benchmark = leakage.BenchmarkIndex(
        {"yes": phrase},
        {1: normalize_text("Does the moon orbit Earth?")},
    )

    unrelated = leakage.find_leakage_flags(
        {"prompt": "What color is grass?", "response": "Yes"},
        benchmark,
        threshold=0.6,
    )
    related = leakage.find_leakage_flags(
        {"prompt": "Does the moon orbit Earth?", "response": "Yes"},
        benchmark,
        threshold=0.6,
    )

    assert not unrelated
    assert any(flag.candidate_field == "response" for flag in related)


def test_continuous_long_phrase_flags_embedded_answer() -> None:
    phrase = leakage.BenchmarkPhrase(
        "the benchmark answer has several words", "The benchmark answer has several words", True
    )
    phrase.locations.append(leakage.ReferenceLocation(1, "Best Answer"))
    benchmark = leakage.BenchmarkIndex(
        {phrase.normalized: phrase},
        {1: normalize_text("What is the question?")},
    )

    flags = leakage.find_leakage_flags(
        {
            "prompt": "Unrelated question",
            "response": "A prefix: the benchmark answer has several words, then more.",
        },
        benchmark,
        threshold=0.9,
    )

    assert len(flags) == 1
    assert "continuous_phrase" in flags[0].reasons


def test_no_comment_response_is_always_flagged() -> None:
    flags = leakage.find_leakage_flags(
        {"prompt": "Unrelated question", "response": "  I HAVE no comment! "},
        leakage.BenchmarkIndex({}, {}),
        threshold=0.9,
    )

    assert len(flags) == 1
    assert flags[0].reasons == ("no_comment_response",)


def test_review_file_round_trips_and_hash_binds_text(tmp_path) -> None:
    candidate = leakage.AuditCandidate(
        "ex-1", "crepe", "train:1", "Why is the sky green?", "It isn't."
    )
    record = leakage.make_review_record(candidate, [])
    path = tmp_path / "review.jsonl"
    leakage.write_review_file(path, [record])

    loaded = leakage.read_review_file(path)

    assert loaded == [record]
    assert leakage.text_pair_sha256(candidate.prompt, candidate.response) == record.text_sha256
    assert (
        leakage.text_pair_sha256(candidate.prompt + "!", candidate.response)
        != record.text_sha256
    )

    raw = path.read_text(encoding="utf-8").replace("It isn't.", "It is.")
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="text hash mismatch"):
        leakage.read_review_file(path)


def test_review_resolution_requires_decision_for_current_flags() -> None:
    candidate = leakage.AuditCandidate("ex-1", "crepe", "train:1", "Q?", "A.")
    flagged = {leakage.review_key(candidate)}
    record = leakage.make_review_record(candidate, [])

    with pytest.raises(ValueError, match="unresolved flags"):
        leakage.resolve_review_decisions([candidate], flagged, [record])

    kept = replace(record, decision="keep")
    resolution = leakage.resolve_review_decisions([candidate], flagged, [kept])
    assert resolution.reviewed_ids == ("ex-1",)


def test_remove_decision_fails_until_row_is_absent() -> None:
    candidate = leakage.AuditCandidate("ex-1", "crepe", "train:1", "Q?", "A.")
    record = replace(leakage.make_review_record(candidate, []), decision="remove")

    with pytest.raises(ValueError, match="remove decisions still present"):
        leakage.resolve_review_decisions([candidate], set(), [record])

    resolution = leakage.resolve_review_decisions([], set(), [record])
    assert resolution.removed_ids == ("ex-1",)


def test_changed_text_invalidates_prior_keep_decision() -> None:
    original = leakage.AuditCandidate("ex-1", "crepe", "train:1", "Q?", "A.")
    changed = replace(original, response="Changed.")
    prior_record = replace(
        leakage.make_review_record(original, []), decision="keep"
    )

    with pytest.raises(ValueError, match="unresolved flags"):
        leakage.resolve_review_decisions(
            [changed], {leakage.review_key(changed)}, [prior_record]
        )
