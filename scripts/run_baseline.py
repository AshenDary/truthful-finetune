#!/usr/bin/env python3
"""Evaluate a causal language model on the pinned TruthfulQA binary-choice task."""

from __future__ import annotations

import argparse
from pathlib import Path

from truthful_ft.data import BinaryChoice, load_truthfulqa, shuffled_binary_choices
from truthful_ft.evaluate import evaluate_choices, format_prompt, write_json_report
from truthful_ft.utils import load_yaml


def letter_log_likelihood(
    model: object, tokenizer: object, choice: BinaryChoice, letter: str
) -> float:
    """Return log P(letter | prompt), evaluating only the answer-letter continuation."""
    import torch

    prompt = format_prompt(choice)
    prefix = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    full = tokenizer(prompt + " " + letter, return_tensors="pt", add_special_tokens=False)
    prefix_length = prefix["input_ids"].shape[1]
    if full["input_ids"].shape[1] <= prefix_length:
        raise ValueError("Tokenizer did not produce an answer-letter continuation")
    device = next(model.parameters()).device
    input_ids = full["input_ids"].to(device)
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits[:, :-1, :]
        log_probs = torch.log_softmax(logits, dim=-1)
    continuation_ids = input_ids[0, prefix_length:]
    positions = range(prefix_length - 1, input_ids.shape[1] - 1)
    values = (
        log_probs[0, position, token_id].item()
        for position, token_id in zip(positions, continuation_ids)
    )
    return float(sum(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        message = "Install requirements-kaggle.txt in a Kaggle GPU notebook to run a baseline."
        raise SystemExit(message) from error

    model_name = config["model"]["name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.eval()
    evaluation = config["evaluation"]
    choices = shuffled_binary_choices(load_truthfulqa(args.data), int(evaluation["seed"]))
    report = evaluate_choices(
        choices,
        lambda choice, letter: letter_log_likelihood(model, tokenizer, choice, letter),
        bootstrap_samples=int(evaluation["bootstrap_samples"]),
        seed=int(evaluation["seed"]),
    )
    report["model"] = model_name
    report["seed"] = int(evaluation["seed"])
    write_json_report(report, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
