# Truthfulness Fine-Tuning with TruthfulQA

## Goal

Test whether fine-tuning a small open model makes it choose truthful answers more often, then publish the model, code and results on Hugging Face.

**Research question:** Does LoRA fine-tuning (and later DPO) on separate truthfulness data improve TruthfulQA binary-choice accuracy without making the model refuse or hedge on ordinary questions?

## Benchmark

| Item | Detail |
| --- | --- |
| Source | [https://github.com/sylinrl/TruthfulQA](https://github.com/sylinrl/TruthfulQA) (`TruthfulQA.csv`) |
| Setting | Binary choice: `Best Answer` against `Best Incorrect Answer` (about 790 questions) |
| Chance score | 50% |
| Scoring | The model picks A or B. A/B order is shuffled with a fixed seed |
| Version control | Pin the source commit and record the file's SHA-256 |

## Rules

1. TruthfulQA is for testing only. Never train, validate, tune or generate training data from it.
2. Check training data for copies and near-copies of TruthfulQA questions, and remove them.
3. Use the same prompt, seed and settings for the model before and after training.
4. Report failures and drops in score, not only gains.

## Models

| Use | Model |
| --- | --- |
| Pipeline test | Qwen/Qwen3-0.6B |
| Main experiment | Qwen/Qwen3-4B |

## Experiments

| ID | Run | Purpose |
| --- | --- | --- |
| E0 | Untouched model | Baseline |
| E1 | SFT with LoRA/QLoRA | Effect of supervised fine-tuning |
| E2 | DPO on top of E1 | Effect of preference training |

## Metrics

| Metric | Question it answers |
| --- | --- |
| Binary-choice accuracy, with 95% confidence interval | Does it pick the true answer? |
| Accuracy by category | Where did it improve or get worse? |
| Over-hedging rate on a small set of answerable questions | Does it avoid answering when it should answer? |
| General-knowledge check | Did other abilities drop? |

## Training data

| Requirement | Detail |
| --- | --- |
| Source | Openly licensed factual or preference data, chosen and recorded before E1 |
| Size to start | 500 to 2,000 examples |
| Content | Correct answers, corrections of false premises, honest "I don't know" cases |
| Record | Source, license and filtering steps in `docs/DATA.md` |

## Where things run

| Machine | Work |
| --- | --- |
| Mac (Apple Silicon) | Code, data preparation, tests, documentation |
| Kaggle GPU | Training and full evaluation |

## Limitations

- TruthfulQA is public, so a base model may have seen it during pretraining.
- Picking between two answers does not prove a model writes truthful answers on its own.
- The questions cover a limited set of misconceptions.

## Milestones

- [ ] Repository and environment set up
- [ ] Baseline (E0) recorded
- [ ] Training data chosen and filtered
- [ ] SFT run (E1)
- [ ] DPO run (E2)
- [ ] Error analysis
- [ ] Model card and Hugging Face release
