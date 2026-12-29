#!/usr/bin/env python3
"""Evaluate a causal language model on the pinned TruthfulQA binary-choice task."""

from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from truthful_ft.data import (
    TRUTHFULQA_CSV_SHA256,
    TRUTHFULQA_ROW_COUNT,
    TRUTHFULQA_SOURCE_COMMIT,
    BinaryChoice,
    shuffled_binary_choices,
    validate_truthfulqa_file,
)
from truthful_ft.evaluate import evaluate_choices, format_prompt, write_json_report
from truthful_ft.utils import load_yaml


def sha256_file(path: Path) -> str:
    """Return a file digest for immutable run provenance."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def letter_log_likelihood(
    model: object, tokenizer: object, choice: BinaryChoice, letter: str, prompt_template: str
) -> float:
    """Return log P(letter | prompt), evaluating only the answer-letter continuation."""
    import torch

    prompt = format_prompt(choice, prompt_template)
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    letter_ids = tokenizer.encode(letter, add_special_tokens=False)
    if len(letter_ids) != 1:
        raise ValueError(f"Answer letter {letter!r} must be exactly one token")
    rendered_ids = tokenizer.encode(rendered, add_special_tokens=False)
    full_ids = tokenizer.encode(rendered + letter, add_special_tokens=False)
    prefix_length = len(rendered_ids)
    if full_ids[:prefix_length] != rendered_ids:
        raise ValueError("Rendered chat prompt was not preserved when appending the letter")
    if full_ids[prefix_length:] != letter_ids:
        raise ValueError("Appending the answer letter requires no leading space")
    full = torch.tensor([full_ids], dtype=torch.long)
    if len(full_ids) <= prefix_length:
        raise ValueError("Tokenizer did not produce an answer-letter continuation")
    device = next(model.parameters()).device
    input_ids = full.to(device)
    with torch.inference_mode():
        logits = model(input_ids=input_ids).logits[:, :-1, :]
        log_probs = torch.log_softmax(logits.float(), dim=-1)
    continuation_ids = input_ids[0, prefix_length:]
    positions = range(prefix_length - 1, input_ids.shape[1] - 1)
    values = (
        log_probs[0, position, token_id].item()
        for position, token_id in zip(positions, continuation_ids)
    )
    return float(sum(values))


def runtime_metadata(torch: Any, transformers: Any) -> dict[str, Any]:
    """Capture the runtime facts needed to interpret a GPU evaluation."""
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def git_metadata() -> dict[str, Any]:
    """Record the exact repository state used for the evaluation."""
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    dirty_output = subprocess.run(
        ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
    ).stdout
    return {"commit": commit, "dirty": bool(dirty_output.strip())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/base.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_yaml(args.config)
    records = validate_truthfulqa_file(args.data)
    run_git_metadata = git_metadata()
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        message = "Install requirements-kaggle.txt in a Kaggle GPU notebook to run a baseline."
        raise SystemExit(message) from error

    model_config = config["model"]
    evaluation = config["evaluation"]
    inference = config["inference"]
    model_name = model_config["name"]
    model_revision = model_config["revision"]
    prompt_template = evaluation["prompt_template"]
    if not isinstance(model_revision, str) or model_revision == "TODO":
        raise ValueError("Model revision must be an immutable commit hash")
    if not isinstance(prompt_template, str):
        raise ValueError("evaluation.prompt_template must be a string")
    if inference["torch_dtype"] not in {"bfloat16", "float16", "float32"}:
        raise ValueError("inference.torch_dtype must be bfloat16, float16, or float32")
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        revision=model_revision,
        torch_dtype=getattr(torch, inference["torch_dtype"]),
        device_map=inference["device_map"],
    )
    model.eval()
    choices = shuffled_binary_choices(records, int(evaluation["seed"]))
    report = evaluate_choices(
        choices,
        lambda choice, letter: letter_log_likelihood(
            model, tokenizer, choice, letter, prompt_template
        ),
        bootstrap_samples=int(evaluation["bootstrap_samples"]),
        seed=int(evaluation["seed"]),
    )
    report["provenance"] = {
        "experiment_id": config.get("experiment_id"),
        "model": {"name": model_name, "revision": model_revision},
        "truthfulqa": {
            "source_commit": TRUTHFULQA_SOURCE_COMMIT,
            "csv_sha256": sha256_file(args.data),
            "expected_csv_sha256": TRUTHFULQA_CSV_SHA256,
            "expected_rows": TRUTHFULQA_ROW_COUNT,
            "rows": len(records),
        },
        "evaluation": {
            "prompt_template": prompt_template,
            "seed": int(evaluation["seed"]),
            "bootstrap_samples": int(evaluation["bootstrap_samples"]),
            "chat_template": True,
            "enable_thinking": False,
            "both_order_scoring": True,
        },
        "git": run_git_metadata,
        "inference": dict(inference),
        "config_sha256": sha256_file(args.config),
        "runtime": runtime_metadata(torch, transformers),
    }
    write_json_report(report, args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
