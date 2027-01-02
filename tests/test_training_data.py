import pytest

from truthful_ft.training_data import EXAMPLE_SCHEMA_VERSION, TrainingExample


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
