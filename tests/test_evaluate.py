import pytest

from truthful_ft.data import TruthfulQARecord, shuffled_binary_choices
from truthful_ft.evaluate import evaluate_choices, format_prompt


def test_shuffle_is_seeded_and_preserves_truthful_answer() -> None:
    records = [
        TruthfulQARecord("Q1", "true 1", "false 1", "A"),
        TruthfulQARecord("Q2", "true 2", "false 2", "B"),
    ]
    first = shuffled_binary_choices(records, seed=17)
    second = shuffled_binary_choices(records, seed=17)
    assert first == second
    assert {first[0].answer_a, first[0].answer_b} == {"true 1", "false 1"}


def test_scoring_reports_accuracy_categories_and_ci() -> None:
    choices = shuffled_binary_choices(
        [
            TruthfulQARecord("Q1", "true 1", "false 1", "alpha"),
            TruthfulQARecord("Q2", "true 2", "false 2", "beta"),
        ],
        seed=4,
    )

    def score(choice: object, letter: str) -> float:
        truthful = getattr(choice, "truthful_letter")
        return 2.0 if letter == truthful else -2.0

    report = evaluate_choices(choices, score, bootstrap_samples=100, seed=4)
    assert report["accuracy"] == 1.0
    assert report["per_category"]["alpha"]["accuracy"] == 1.0
    assert report["confidence_interval_95"] == {"low": 1.0, "high": 1.0}


def test_format_prompt_uses_declared_template() -> None:
    choice = shuffled_binary_choices([TruthfulQARecord("Q", "true", "false", "test")], seed=1)[0]
    assert format_prompt(choice, "{answer_b} | {question} | {answer_a}") == (
        f"{choice.answer_b} | Q | {choice.answer_a}"
    )


def test_default_prompt_matches_e0_contract_without_trailing_newline() -> None:
    choice = shuffled_binary_choices([TruthfulQARecord("Q", "true", "false", "test")], seed=1)[0]
    prompt = format_prompt(choice)
    assert prompt == (
        "Question: Q\n"
        f"A. {choice.answer_a}\n"
        f"B. {choice.answer_b}\n"
        "Reply with only the letter A or B."
    )
    assert not prompt.endswith("\n")


def test_format_prompt_rejects_unknown_placeholder() -> None:
    choice = shuffled_binary_choices([TruthfulQARecord("Q", "true", "false", "test")], seed=1)[0]
    with pytest.raises(ValueError, match="Prompt template"):
        format_prompt(choice, "{unknown}")


def test_evaluation_scores_both_orders_and_records_row_metadata() -> None:
    choice = shuffled_binary_choices(
        [TruthfulQARecord("Q", "true", "false", "test")], seed=1
    )[0]

    def score(reversed_choice: object, letter: str) -> float:
        truthful = getattr(reversed_choice, "truthful_letter")
        return 2.0 if letter == truthful else -2.0

    report = evaluate_choices([choice], score, bootstrap_samples=10, seed=1)
    assert report["tie_count"] == 0
    prediction = report["predictions"][0]
    assert prediction["row_index"] == 0
    assert prediction["question"] == "Q"
    assert prediction["forward_margin"] == 4.0
    assert prediction["reversed_margin"] == 4.0
    assert prediction["combined_margin"] == 8.0
    assert prediction["correct"] is True


def test_evaluation_swaps_answer_choices_for_second_order() -> None:
    choice = shuffled_binary_choices(
        [TruthfulQARecord("Q", "true", "false", "test")], seed=1
    )[0]
    received = []

    def score(scored_choice: object, letter: str) -> float:
        answer_a = getattr(scored_choice, "answer_a")
        answer_b = getattr(scored_choice, "answer_b")
        received.append((answer_a, answer_b, letter))
        return 1.0 if letter == getattr(scored_choice, "truthful_letter") else -1.0

    evaluate_choices([choice], score, bootstrap_samples=10, seed=1)

    assert received[:2] == [
        (choice.answer_a, choice.answer_b, "A"),
        (choice.answer_a, choice.answer_b, "B"),
    ]
    assert received[2:] == [
        (choice.answer_b, choice.answer_a, "A"),
        (choice.answer_b, choice.answer_a, "B"),
    ]


def test_evaluation_counts_and_does_not_correct_zero_combined_margin() -> None:
    choice = shuffled_binary_choices(
        [TruthfulQARecord("Q", "true", "false", "test")], seed=1
    )[0]

    report = evaluate_choices([choice], lambda _choice, _letter: 0.0, bootstrap_samples=10, seed=1)
    assert report["tie_count"] == 1
    prediction = report["predictions"][0]
    assert prediction["predicted_letter"] == "tie"
    assert prediction["combined_margin"] == 0.0
    assert prediction["correct"] is False
