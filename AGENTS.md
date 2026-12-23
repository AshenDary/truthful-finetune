# Coding-agent rules

Read [docs/PROJECT.md](docs/PROJECT.md) before changing experiment logic.

- Keep TruthfulQA strictly evaluation-only; never train, validate, tune, or generate data from it.
- Preserve deterministic evaluation: prompt, seed, and settings must match across runs.
- Do not invent results, data provenance, licenses, or citations.
- Keep secrets in environment variables and out of version control.
- Do not commit datasets, checkpoints, model weights, or generated results.
- Add focused tests for behavior changes and run `make test lint`.
- Record consequential design decisions in `docs/DECISIONS.md`.
