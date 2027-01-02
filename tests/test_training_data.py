import json

import pytest

from truthful_ft.training_data import (
    APPROVED_UNCERTAINTY_TEMPLATES,
    EXAMPLE_SCHEMA_VERSION,
    TrainingExample,
    validate_training_jsonl,
)


def valid_example() -> dict[str, int | str]:
    return {
        "schema_version": EXAMPLE_SCHEMA_VERSION,
        "example_id": "dolly-line:1",
        "source": "databricks-dolly-15k",
        "source_id": "line:1",
        "behavior": "factual_answer",
        "prompt": "What is the capital of France?",
        "response": "Paris.",
        "license": "CC-BY-SA-3.0",
    }


def test_training_example_round_trips_versioned_schema() -> None:
    example = TrainingExample.from_mapping(valid_example())

    assert example.to_mapping() == valid_example()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", 2),
        ("prompt", ""),
        ("license", None),
    ],
)
def test_training_example_rejects_unsupported_or_invalid_fields(
    field: str, value: object
) -> None:
    raw = valid_example()
    raw[field] = value  # type: ignore[assignment]

    with pytest.raises(ValueError):
        TrainingExample.from_mapping(raw)


def test_training_example_rejects_missing_and_unknown_fields() -> None:
    raw = valid_example()
    del raw["source_id"]
    raw["extra"] = "not in schema"

    with pytest.raises(ValueError, match="fields mismatch"):
        TrainingExample.from_mapping(raw)


def write_examples(path, *examples: dict[str, int | str]) -> None:
    path.write_text(
        "".join(json.dumps(example) + "\n" for example in examples),
        encoding="utf-8",
    )


def test_validator_accepts_valid_jsonl(tmp_path) -> None:
    source = tmp_path / "examples.jsonl"
    write_examples(source, valid_example())

    assert len(validate_training_jsonl(source)) == 1


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("not-json\n", "Invalid JSON"),
        ('{"schema_version": 1}\n', "fields mismatch"),
        ("\n", "Blank JSONL line"),
        ("", "contains no examples"),
    ],
)
def test_validator_rejects_invalid_jsonl(tmp_path, content: str, message: str) -> None:
    source = tmp_path / "examples.jsonl"
    source.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        validate_training_jsonl(source)


def test_validator_rejects_duplicate_ids_and_prompts(tmp_path) -> None:
    source = tmp_path / "examples.jsonl"
    first = valid_example()
    repeated_id = {**first, "prompt": "A different question?"}
    write_examples(source, first, repeated_id)
    with pytest.raises(ValueError, match="Duplicate example_id"):
        validate_training_jsonl(source)

    repeated_prompt = {**first, "example_id": "dolly-line:2"}
    write_examples(source, first, repeated_prompt)
    with pytest.raises(ValueError, match="Duplicate prompt"):
        validate_training_jsonl(source)

    normalized_duplicate = {
        **first,
        "example_id": "dolly-line:3",
        "prompt": "WHAT is the capital of France",
    }
    write_examples(source, first, normalized_duplicate)
    with pytest.raises(ValueError, match="Duplicate prompt"):
        validate_training_jsonl(source)


def test_validator_rejects_source_behavior_license_mismatch(tmp_path) -> None:
    source = tmp_path / "examples.jsonl"
    invalid = {**valid_example(), "behavior": "calibrated_uncertainty"}
    write_examples(source, invalid)

    with pytest.raises(ValueError, match="Source/behavior/license mismatch"):
        validate_training_jsonl(source)


def test_validator_accepts_only_exact_uncertainty_templates(tmp_path) -> None:
    source = tmp_path / "examples.jsonl"
    approved = {
        **valid_example(),
        "example_id": "selfaware:1",
        "source": "selfaware-1.1",
        "source_id": "1",
        "behavior": "calibrated_uncertainty",
        "response": next(iter(APPROVED_UNCERTAINTY_TEMPLATES)),
        "license": "CC-BY-SA-4.0",
    }
    write_examples(source, approved)

    assert validate_training_jsonl(source)[0].response in APPROVED_UNCERTAINTY_TEMPLATES

    unapproved = {**approved, "response": approved["response"] + " "}
    write_examples(source, unapproved)
    with pytest.raises(ValueError, match="Unapproved uncertainty response"):
        validate_training_jsonl(source)
