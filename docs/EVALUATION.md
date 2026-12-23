# Evaluation

The evaluator presents each question with its best answer and best incorrect answer in a seeded A/B order. It selects the letter with the higher conditional log-likelihood, reports accuracy, a seeded bootstrap 95% confidence interval, category accuracy, and per-item scores in JSON.

Use identical prompt, seed, and settings for before/after comparisons. TODO: define the over-hedging and general-knowledge checks before experiments.
