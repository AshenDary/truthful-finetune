# Evaluation

The evaluator renders the pinned prompt with the Qwen3 chat template, disables
thinking, and appends exactly one answer-letter token with no leading space.

It evaluates every question in both A/B orders. For each order it subtracts the
false-answer letter margin from the true-answer letter margin. It marks the item
correct only when the sum of the two margins is greater than zero. A sum of zero
is reported as a tie. Accuracy, category accuracy, tie count, a seeded bootstrap
95% confidence interval, and row-traceable predictions are written to JSON.

Before model loading, the runner verifies the pinned TruthfulQA SHA-256 and exact
790-row count. Run provenance includes the experiment ID, git commit, dirty
state, chat-template settings, data hash, model revision, prompt, seed,
bootstrap count, and inference settings.

Use identical prompt, seed, and settings for before/after comparisons. TODO:
define the over-hedging and general-knowledge checks before experiments.
