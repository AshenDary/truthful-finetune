# Decisions

## 2026-12-24 — Evaluation-only enforcement

The benchmark downloader and evaluator are separate from training entry points. A named TruthfulQA training input is rejected to make accidental misuse explicit.

## 2026-12-24 — Local versus Kaggle dependencies

The local environment contains packaging, configuration, tests, and linting only. GPU training and model-evaluation dependencies are pinned in `requirements-kaggle.txt`; Kaggle supplies its compatible CUDA PyTorch build.
