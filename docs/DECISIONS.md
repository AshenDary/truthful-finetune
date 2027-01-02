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

> E1 source choices in this entry are superseded by the 2026-12-30 E1 approved data sources entry below. The PR quality checks still apply.

E1 uses explicitly sourced factual, false-premise-correction, and calibrated-
uncertainty examples, with a fixed 1,500-example target and recorded source IDs
and seed. FreshQA remains conditional on verifying the separately hosted sheet's
license. TruthfulQA remains evaluation-only. Pull requests and pushes to `main`
run tests and lint; benchmark scores are not CI merge gates because evaluation
uses the separately provisioned Kaggle environment and no score threshold has
been approved.

## 2026-12-29 — E0 chat and paired-order scoring

E0 uses the post-trained Qwen3-4B chat template with generation prompting enabled
and thinking disabled. The final user instruction requires an answer containing
only `A` or `B`, and the continuation is appended without a leading space.

Both A/B positions are scored for every row. A row is correct only when the sum
of its two true-minus-false margins is positive; zero is a tie. This prevents a
single letter position or bf16 logit precision from deciding the result. Predictions
include row index and question text for traceability.

E0 also runs a no-question control using the same answer choices and chat settings.
The pinned TruthfulQA commit, CSV SHA-256, and exact 790-row count are shared
constants in the evaluation package. The runner rejects mismatches before loading
a model.

## 2026-12-30 — E1 approved data sources

The E1 source policy approves Dolly 15k, the pinned CREPE labeled train split,
and SelfAware 1.1. Dolly uses commit
`2305eb7f2f4b3beb2379f34c6addf335b46c4b43` and source SHA-256
`e442d96b320010510c67a6cc0a86ea988a2a6f71c7570d1afbdf4fa631896e58`; CREPE uses
repository commit `c1c88fe92ded86a1f5d4b4bcbabd0177b2263d3a` and archive
SHA-256 `707bed3a4f233e45c8da9991ba01a1ebd67070e547cc70e1a2d330870c7f681e`;
SelfAware uses repository commit
`adb132ba9540d253d6c86204bc4533039ef8a79f`, data SHA-256
`bf5fe82c9efac602b7e76696f9f427a8e75938d5a2186db3ad71be8363f12e11`, and
review metadata SHA-256
`be2c7c82fcb1dbe555f6dd3f9cabad509c6b0654dd6abd56252733e0d8bfc94d`.

The allocation is 800 Dolly, 450 CREPE, and up to 120 SelfAware examples, for
at most 1,370 examples. Source filtering may reduce the total. Preference-data
selection moves to issue #8.

OpenBookQA, FreshQA, FalseQA, and (QA)^2 are rejected. (QA)^2 is pinned to
`najoungkim/QAQA` commit `9f50b2bf9c5944ece387d450b00bc3888ec1c702`; its README
marks the evaluation set as not for training and uses a canary. The canary value
is not recorded in this repository.

CREPE is approved only for research and non-commercial use, with question and
correction fields only and no comment field. CREPE data must not be committed
or redistributed from this repository; commercial use requires separate rights
review.

Six fixed uncertainty templates were drafted by Claude and then reviewed and
approved by the owner. They are the only exception to the rule against
LLM-written training responses.

The 133 SelfAware records are a mechanical pre-hand-picking count. Final
hand-picked selections are deferred to issue #4, with opinion and philosophical
records excluded and the final uncertainty count capped at 120.

Selection review adds these exclusions. Dolly rows that are time-dependent,
seek advice, or rely on a false or outdated assumption are excluded. CREPE
selection requires a manual review of every retained row; wrong, speculative,
weak, inappropriate, and Reddit-context-dependent rows are dropped. CREPE uses
the first correction only, unchanged, without joining multiple corrections.
SelfAware selection also drops thought experiments and questions for which real
evidence supports an answer.

## 2026-12-30 — Issue #3 calibration pools

For leakage-threshold calibration only, build temporary in-memory source pools
with the mechanical Dolly, CREPE, and SelfAware filters recorded in `DATA.md`.
Require exact counts of 3,099, 907, and 133 after verifying the pinned source
checksums; stop before matching if any count differs. This calibration is not
the E1 dataset and does not authorize training, hand selection, or template
assignment.

## 2026-12-30 — Issue #3 leakage decisions

Select threshold 0.6 for the final audit. The bulk command marked 343 candidate
rows for removal (338 Dolly, 3 CREPE, and 2 SelfAware; 671 evidence matches),
without individual review. Those rows must be absent from any final audit input.
When a response exactly matches one of the six approved uncertainty templates,
skip response matching but still check its prompt, avoiding a false flag from
the templates' “I don't know” wording.
