# Decisions

## 2026-12-24 — Evaluation-only enforcement

The benchmark downloader and evaluator are separate from training entry points. A named TruthfulQA training input is rejected to make accidental misuse explicit.

## 2026-12-24 — Local versus Kaggle dependencies

The local environment contains packaging, configuration, tests, and linting only. GPU training and model-evaluation dependencies are pinned in `requirements-kaggle.txt`; Kaggle supplies its compatible CUDA PyTorch build.

## 2026-12-27 — E0 is a pinned Qwen3-4B evaluation contract

E0 uses `Qwen/Qwen3-4B` at an immutable Hugging Face revision rather than the
0.6B pipeline-test model. The evaluator renders the committed prompt template
and stores model/data/config/runtime provenance in its ignored report. This makes
the actual Kaggle result auditable while keeping generated predictions out of Git.

## 2026-12-27 — E1 source policy and PR quality checks

E1 uses explicitly sourced factual, false-premise-correction, and calibrated-
uncertainty examples, with a fixed 1,500-example target and recorded source IDs
and seed. FreshQA remains conditional on verifying the separately hosted sheet's
license. TruthfulQA remains evaluation-only. Pull requests and pushes to `main`
run tests and lint; benchmark scores are not CI merge gates because evaluation
uses the separately provisioned Kaggle environment and no score threshold has
been approved.
