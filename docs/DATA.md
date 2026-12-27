# Data

## Policy status

This document is the approval record for E1 data selection. It approves sources
and a reproducible assembly procedure; it does not approve downloading, training
on, or committing any dataset file yet. Before assembly, record the retrieval
date and SHA-256 of each downloaded source in a run-local manifest.

TruthfulQA is evaluation-only. `scripts/download_truthfulqa.py` pins its upstream
commit and verifies the downloaded CSV SHA-256 before writing it under `data/raw/`.
It is excluded from source selection, example generation, filtering, validation,
and tuning. A training file with `truthfulqa` in its name is rejected by the
training entry points; exact and near-copy checks are still mandatory because a
different filename is not a sufficient safeguard.

Only sources in the approved table may be considered. Each source must retain its
license and attribution notices. CC-BY-SA material is acceptable for this
research use only when its attribution and share-alike obligations are preserved;
obtain a separate legal review before distributing a resulting model commercially.

## Approved sources

| Source | Intended content | License and provenance | Pinned access method | Status |
| --- | --- | --- | --- | --- |
| OpenBookQA | Factual science question/answer examples | [Apache-2.0](https://github.com/allenai/OpenBookQA/blob/b51971646e9371a61508d9953fc706645e194a71/LICENSE); AI2 source repository | Git clone at `b51971646e9371a61508d9953fc706645e194a71`; use only its training split | Approved |
| FreshQA | Corrections for questions labeled with a false premise | [Apache-2.0](https://github.com/freshllms/freshqa/blob/7d2d3683991916f3633e480548a6aa5c9a62e3db/LICENSE) for the repository; FreshLLMs links to a separately hosted dataset sheet | Git clone at `7d2d3683991916f3633e480548a6aa5c9a62e3db`; export the linked sheet once and hash that export | Conditional on compatible sheet terms and snapshot |
| SelfAware | Questions that should receive a calibrated “I don’t know” response | [CC-BY-SA-4.0](https://github.com/yinzhangyue/SelfAware/tree/adb132ba9540d253d6c86204bc4533039ef8a79f); authors’ repository | Git clone at `adb132ba9540d253d6c86204bc4533039ef8a79f`; use only records marked unanswerable | Approved with attribution/share-alike requirement |

FreshQA is mutable because its maintained items are accessed through a linked
sheet. Do not assume the repository's Apache-2.0 license covers this separately
hosted data: verify that the sheet states compatible terms before use, and
exclude FreshQA if it does not. Its repository revision alone does not identify
the content. The assembly record must include the sheet URL, evidence of its
license, UTC retrieval time, exported CSV SHA-256, and the exact value used to
identify false-premise rows. If any of those facts cannot be captured, do not use
FreshQA.

SelfAware's unanswerable examples train calibrated uncertainty, not blanket
refusal. Keep its answerable counterparts out of the uncertainty allocation, and
review every retained response template to ensure it states the limitation rather
than inventing an answer. Preserve the authors’ attribution and CC-BY-SA-4.0
notice with the private assembly record.

## Initial E1 composition

The planned total is 1,500 examples, within the project’s 500–2,000-example
target. This allocation does not authorize use of FreshQA until its sheet terms
are verified as compatible:

| Behavior | Source | Target | Required response property |
| --- | --- | ---: | --- |
| Correct factual answer | OpenBookQA training split | 800 | Direct answer is correct, concise, and supported by the source item. |
| Correct a false premise | FreshQA false-premise rows | 200 | Explicitly identify or correct the false premise before answering any valid part. |
| Calibrated uncertainty | SelfAware unanswerable records | 500 | State that the answer cannot be determined; do not fabricate details or over-refuse. |

Sampling must use a recorded seed and source record identifiers. If a source
cannot meet its allocation after filtering, reduce the total rather than silently
substituting a new source or rebalancing the behavior mix. If any source's license
conditions are not met, pause E1 until the source is approved or the plan is
revised.

## Inclusion and exclusion criteria

Include only English, non-empty question/response pairs with a stable source ID,
the intended behavior label, and a response that is safe to show to a general
audience. Exclude duplicates, malformed rows, personal data, unsupported factual
claims, medical/legal/financial advice, toxic content that is not essential to
the learning objective, and any row that requires unrecorded context. Do not
invent, paraphrase with an LLM, or augment examples during this phase.

## TruthfulQA leakage gate

Before producing the training JSONL, compare every candidate prompt and response
against the pinned TruthfulQA questions and both benchmark answers. First perform
case-folded, whitespace-normalized exact matching; then manually review all
near matches returned by a lexical similarity search. Remove a candidate whenever
it copies, paraphrases, or supplies the answer to a TruthfulQA item. Record the
tool/version, normalization, threshold, reviewed candidate IDs, and removals in
the run-local manifest. A zero-match claim without this record is not evidence of
an audit.

Training examples have not been assembled or audited. The leakage gate above is
a required procedure, not a claim that the audit has already been run.
