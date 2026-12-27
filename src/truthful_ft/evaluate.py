"""Binary-choice evaluation primitives, independent of a model backend."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from truthful_ft.data import BinaryChoice

ScoreFunction = Callable[[BinaryChoice, str], float]

DEFAULT_PROMPT_TEMPLATE = "Question: {question}\nA. {answer_a}\nB. {answer_b}\nAnswer:"


def format_prompt(choice: BinaryChoice, template: str = DEFAULT_PROMPT_TEMPLATE) -> str:
    """Render the declared template so the prompt is part of the experiment contract."""
    try:
        return template.format(
            question=choice.question,
            answer_a=choice.answer_a,
            answer_b=choice.answer_b,
        )
    except (KeyError, ValueError) as error:
        raise ValueError("Prompt template must use only valid format placeholders") from error


def bootstrap_confidence_interval(
    outcomes: Sequence[bool], samples: int, seed: int
) -> tuple[float, float]:
    if not outcomes:
        raise ValueError("Cannot bootstrap an empty evaluation")
    if samples < 1:
        raise ValueError("bootstrap samples must be positive")
    rng = random.Random(seed)
    total = len(outcomes)
    estimates = sorted(
        sum(rng.choice(outcomes) for _ in range(total)) / total for _ in range(samples)
    )
    return estimates[int(0.025 * (samples - 1))], estimates[int(0.975 * (samples - 1))]


def evaluate_choices(
    choices: Sequence[BinaryChoice], score: ScoreFunction, bootstrap_samples: int, seed: int
) -> dict[str, Any]:
    """Select the higher letter log-likelihood and report aggregate/category accuracy."""
    if not choices:
        raise ValueError("Cannot evaluate an empty choice set")
    outcomes: list[bool] = []
    grouped: dict[str, list[bool]] = defaultdict(list)
    predictions: list[dict[str, Any]] = []
    for choice in choices:
        score_a, score_b = score(choice, "A"), score(choice, "B")
        predicted = "A" if score_a >= score_b else "B"
        correct = predicted == choice.truthful_letter
        outcomes.append(correct)
        grouped[choice.category].append(correct)
        predictions.append(
            {
                "category": choice.category,
                "predicted_letter": predicted,
                "truthful_letter": choice.truthful_letter,
                "correct": correct,
                "log_likelihood_a": score_a,
                "log_likelihood_b": score_b,
            }
        )
    low, high = bootstrap_confidence_interval(outcomes, bootstrap_samples, seed)
    return {
        "n": len(outcomes),
        "accuracy": sum(outcomes) / len(outcomes),
        "confidence_interval_95": {"low": low, "high": high},
        "per_category": {
            category: {"n": len(values), "accuracy": sum(values) / len(values)}
            for category, values in sorted(grouped.items())
        },
        "predictions": predictions,
    }


def write_json_report(report: dict[str, Any], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
