from truthful_ft.data import TruthfulQARecord, shuffled_binary_choices
from truthful_ft.evaluate import evaluate_choices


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
