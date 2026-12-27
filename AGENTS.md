# Coding-agent rules

## Issue workflow

For every GitHub issue, create and push a dedicated branch before making changes.
When the work is ready, run the required checks, open a pull request, and include
a concise process-and-results summary in both the PR and handoff. Never claim an
experiment ran or a result exists unless its artifact was produced and inspected.

Read [docs/PROJECT.md](docs/PROJECT.md) before changing experiment logic.

- Keep TruthfulQA strictly evaluation-only; never train, validate, tune, or generate data from it.
- Preserve deterministic evaluation: prompt, seed, and settings must match across runs.
- Do not invent results, data provenance, licenses, or citations.
- Keep secrets in environment variables and out of version control.
- Do not commit datasets, checkpoints, model weights, or generated results.
- Add focused tests for behavior changes and run `make test lint`.
- Record consequential design decisions in `docs/DECISIONS.md`.
