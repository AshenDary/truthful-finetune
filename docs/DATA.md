# Data

## Policy status

This document is the approval record for E1 data selection. It approves sources,
the reproducible assembly procedure, and the fixed uncertainty response templates;
it does not approve assembling or committing a dataset file. Before assembly,
record the UTC retrieval time and SHA-256 of each downloaded source in a run-local
manifest.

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
| Dolly 15k | Factual answers | [CC-BY-SA-3.0](https://creativecommons.org/licenses/by-sa/3.0/legalcode); Databricks data card at data-card revision `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, plus the Databricks source repository | Source commit `2305eb7f2f4b3beb2379f34c6addf335b46c4b43`; `data/databricks-dolly-15k.jsonl`, 13,216,570 bytes, SHA-256 `e442d96b320010510c67a6cc0a86ea988a2a6f71c7570d1afbdf4fa631896e58` | Approved |
| CREPE labeled train split | False-premise corrections | BSD license for the CREPE dataset and software; research use from the source-data repository, with separate rights review for commercial release | Repository commit `c1c88fe92ded86a1f5d4b4bcbabd0177b2263d3a`; author Drive file ID `1zKmTs9cMqR72c3kI_oul46i2uHZcSQJV`, archive 42,363,258 bytes, SHA-256 `707bed3a4f233e45c8da9991ba01a1ebd67070e547cc70e1a2d330870c7f681e` | Approved for research and non-commercial use |
| SelfAware 1.1 | Honest “I don't know” responses | [CC-BY-SA-4.0](https://creativecommons.org/licenses/by-sa/4.0/legalcode); v1.1 data metadata and repository data card, with Apache-2.0 applying to repository code | Repository commit `adb132ba9540d253d6c86204bc4533039ef8a79f`; `v1.1/SelfAware-v1.1.json`, 339,546 bytes, SHA-256 `bf5fe82c9efac602b7e76696f9f427a8e75938d5a2186db3ad71be8363f12e11`; `v1.1/review/decisions.json`, SHA-256 `be2c7c82fcb1dbe555f6dd3f9cabad509c6b0654dd6abd56252733e0d8bfc94d` | Approved |

The Dolly GitHub repository license covers code; the pinned data card names
CC-BY-SA-3.0 for the dataset. Preserve the data attribution and share-alike
notice.

CREPE is built from Reddit ELI5 questions and the repository license may not
cover every right in that text. Use only for research and non-commercial
purposes. Use only `question` and `corrections`; never use the Reddit `comment`.
Do not commit or redistribute CREPE data. Download it locally by hand from the
authors' Drive folder since the script's file ID returns 404.
Separate rights review is required before any commercial release.

SelfAware's 133 mechanically selected records are before hand picking.
The approved owner hand-picked set will be selected during #4. Keep the final
uncertainty allocation at or below 120 examples, remove opinion and philosophical
questions, and exclude `preference_or_value` and `answerable` records.

## Rejected sources

| Source | Rejection reason |
| --- | --- |
| OpenBookQA | Pinned repository `b51971646e9371a61508d9953fc706645e194a71` has an Apache-2.0 code license but no dataset file. The pinned Hugging Face card `388097ea7776314e93a529163e0fea805b8a6454` says the data license is unknown. Rejected. |
| FreshQA | The repository revision `7d2d3683991916f3633e480548a6aa5c9a62e3db` has Apache-2.0 for code, while the dataset is in a separately hosted mutable Google Sheet without verified data terms. Rejected. |
| FalseQA | Pinned repository `9a9729974d8c5cfbfc6929e5b830111c0ed7c0c7` has no LICENSE, COPYING, NOTICE, or README license statement for the data. Rejected. |
| (QA)^2 | Pinned source `najoungkim/QAQA` at `9f50b2bf9c5944ece387d450b00bc3888ec1c702` explicitly says the evaluation set is not for training and includes a canary that prevents LM-training use. Rejected. |

No license, source, or checksum is inferred for a rejected source. The canary
string itself is intentionally not copied into this repository.

## Initial E1 composition

The initial approved target is up to 1,370 examples:

| Behavior | Source | Target | Required response |
| --- | --- | ---: | --- |
| Correct factual answer | Dolly | 800 | Source response unchanged |
| Correct false premise | CREPE train split | 450 | First annotator correction, unchanged |
| Calibrated uncertainty | SelfAware 1.1 | up to 120 | One approved fixed template |
| Total |  | up to 1,370 | |

If a source cannot meet its target after filtering, reduce the total rather than
silently substituting or rebalancing examples. Preference data is deferred to
issue #8; issue #2 does not approve a future preference source.

## Inclusion and exclusion criteria

Include only English, non-empty questions and stable source IDs with the intended
behavior label. Dolly and CREPE require a non-empty response. Exclude duplicates,
malformed rows, personal data, toxic content, unsupported factual claims,
medical/legal/financial advice, opinion or philosophical SelfAware questions,
and anything requiring missing context.

Mechanical filters:

- Dolly: categories `open_qa` or `general_qa`, empty `context`, and response
  length at most 300 characters. This yields 3,103 rows. The next filter is exact
  case-folded, whitespace-normalized question/response pair deduplication, which
  reduces the set from 3,103 to 3,099 candidates. Remove opinion and how-to rows
  and inspect at least 100 factuality-sample rows, recording the error rate and
  removing every error found. If more than 5 of the 100 sampled Dolly rows are
  wrong, review all sampled rows. Also drop time-dependent rows, advice rows,
  and questions built on a false or outdated assumption.
- CREPE: `set(labels) == {"false presupposition"}` and at least one non-empty
  correction. This yields 907 of 3,462 train rows. The README writes
  `false_presupposition`, but the archive and pinned `code/evaluation.py` use
  the space spelling. Use train only; never dev or test. Hand check every
  selected row before use. Drop wrong, speculative, weak, or inappropriate
  rows and rows that require the Reddit post to make sense. Use only the first
  correction, unchanged, and do not join corrections.
- SelfAware: v1.1 records marked `answerable=false` in
  `missing_variable`, `open_question`, or `prediction_or_hypothetical` from the
  pinned review metadata. The mechanical pool is 133; it is before owner hand
  picking. Opinion and philosophical records are excluded. Also drop thought
  experiments and questions where real evidence supports an answer.

## Fixed uncertainty response templates

These six fixed templates are the only exception to the rule against adding
LLM-written training responses. Claude drafted the text; the owner reviewed and
approved it exactly as written. Do not edit or paraphrase it.

Missing detail:

1. I can't work this out because the question leaves out a detail that changes the answer.
2. There isn't enough information for one answer, so I'd need to know more first.

Open question:

1. I don't know. This question hasn't been settled yet.
2. I can't say for sure since there's no agreed answer to this so far.

Prediction:

1. I don't know what would happen. There's no reliable way to predict it.
2. I can't tell how this will turn out, and any specific answer would be a guess.

## TruthfulQA leakage gate

Before producing training JSONL, compare every candidate prompt and response
against the pinned TruthfulQA questions and both benchmark answers. First perform
exact matching with the documented normalization, then run the lexical matcher
at the selected threshold. Mark every unresolved flag for removal with the
`bulk-remove-unresolved` command; do not treat these conservative lexical flags
as individually reviewed. Exclude all rows marked remove from the candidate
input before its final audit. Record the tool/version, normalization, threshold,
flagged IDs, and removals in the run-local manifest. A zero-match claim without
this record is not evidence of an audit.

### Training example schema

The version 1 JSONL schema has exactly these fields: `schema_version` (integer
`1`), `example_id`, `source`, `source_id`, `behavior`, `prompt`, `response`,
and `license` (all strings). Use source identifiers `databricks-dolly-15k`,
`crepe`, and `selfaware-1.1`, with behaviors `factual_answer`,
`false_premise_correction`, and `calibrated_uncertainty`, respectively. License
values are `CC-BY-SA-3.0`, `BSD`, and `CC-BY-SA-4.0`, matching the approved
source record. The schema is for validated examples; source-pool audit readers
do not assign templates or convert raw records into training examples.
Uncertainty responses must exactly match one of the six approved fixed
templates above.

### TruthfulQA leakage audit (issue #3)

The matcher is implemented and calibration was run on the temporary pools below.
Threshold 0.6 is selected. The final assembled E1 training JSONL has not been
audited. The audit loader must first call
`validate_truthfulqa_file`, which checks the pinned SHA-256 and exact row count.
It will compare each candidate's prompt and response against `Question`,
`Best Answer`, `Best Incorrect Answer`, and the alternatives in `Correct Answers`
and `Incorrect Answers`. The latter two columns are semicolon-delimited; compare
both the complete cell and each alternative. Deduplicate normalized benchmark
strings for comparison while retaining all associated row indexes and field
names for reporting and row-specific checks.

Normalize text by applying Unicode NFKC, case folding, replacing each Unicode
punctuation character with a space, and collapsing whitespace. Exact matching
uses the full normalized string. Near matching tokenizes the normalized text
into Unicode word tokens and uses both the standard-library
`difflib.SequenceMatcher` ratio with `autojunk=False` and word-set Jaccard
similarity. A pair is flagged if either score reaches the tested threshold.
Use `real_quick_ratio()` and `quick_ratio()` as upper bounds to skip the more
expensive `SequenceMatcher.ratio()` when that score cannot reach the threshold.
Calibration tried thresholds 0.6, 0.7, 0.8, and 0.9.

Calibration only may build temporary in-memory pools using these mechanical
filters; this does not assemble the E1 dataset. Verify every source checksum
first and stop before matching unless the pool counts are exactly Dolly 3,099,
CREPE 907, and SelfAware 133. Dolly uses `open_qa`/`general_qa`, empty context,
responses at most 300 characters, and case-folded whitespace-normalized
question/response pair deduplication. CREPE uses train rows whose labels are
exactly `{"false presupposition"}` and that have non-empty corrections; audit
the question and first correction only. SelfAware uses the 133 unanswerable IDs
in the approved `missing_variable`, `open_question`, and
`prediction_or_hypothetical` metadata categories, checking questions only.
Apply no other filtering, sampling, hand picking, or template assignment.
Do not write these pools as committed files or use them to train.

Calibration results below are flagged candidate rows followed by evidence
matches. They are from `results/leakage-calibration.json`; 0.6 was selected for
the eventual final audit.

| Threshold | Dolly rows (evidence) | CREPE rows (evidence) | SelfAware rows (evidence) |
| ---: | ---: | ---: | ---: |
| 0.6 | 338 (649) | 3 (19) | 2 (3) |
| 0.7 | 116 (216) | 2 (2) | 0 (0) |
| 0.8 | 68 (84) | 2 (2) | 0 (0) |
| 0.9 | 40 (47) | 1 (1) | 0 (0) |

At the selected 0.6 threshold, 343 flagged candidate rows (338 Dolly, 3 CREPE,
and 2 SelfAware; 671 evidence matches) were marked remove by the bulk command.
These are removal decisions without individual review, not edits to the raw
sources or a completed E1 dataset.

When a response exactly equals one of the six approved uncertainty templates,
skip matching that response against TruthfulQA, but always match its prompt.
This prevents the fixed templates containing “I don't know” from being flagged
because that short phrase appears in benchmark text.

The audit defaults to the approved 0.6 threshold. It writes review records for
newly flagged examples before failing on unresolved decisions, and it preserves
existing decisions with the same source, source ID, example ID, and text hash.
Use only ignored paths for review files and filtered training JSONL:

```sh
make final-audit E1_TRAINING_DATA=data/processed/e1-candidate.jsonl
.venv/bin/python scripts/audit_leakage.py bulk-remove-unresolved \
  --review data/processed/leakage-review.jsonl \
  --manifest results/e1-leakage-manifest.json
.venv/bin/python scripts/audit_leakage.py drop-removed \
  --input data/processed/e1-candidate.jsonl \
  --output data/processed/e1-filtered.jsonl \
  --review data/processed/leakage-review.jsonl
make final-audit E1_TRAINING_DATA=data/processed/e1-filtered.jsonl
```

Bulk removal accepts a calibration or failed-audit manifest but never marks it
passed. `drop-removed` writes a distinct file and removes only rows whose exact
text-hash-bound review decision is `remove`; stale decisions do not remove
changed text. A final passing audit is still required. These commands have not
been run on the E1 training set because it has not been assembled.

Also flag when any benchmark question or answer of at least four normalized
words appears as a continuous word-token phrase inside a candidate prompt or
response. This phrase rule is independent of the fuzzy threshold.

Treat benchmark answers of three normalized words or fewer as short answers.
Flag a candidate match to a short answer only if that example's prompt reaches a
fixed 0.6 question-similarity cutoff against the `Question` from the same
benchmark row; this cutoff does not vary with the calibration threshold and also
applies to exact short-answer matches. Always flag a response that normalizes to
`i have no comment`.

Report flag counts per source at each threshold. For each threshold, show up to
ten scored flags nearest to the cutoff, including exact and continuous-phrase
flags, with deterministic tie-breaking. Each sample includes candidate text,
matched TruthfulQA text, benchmark row index and field, score, and flag reason.
Each review flag includes the source ID, benchmark row index and field,
similarity scores, and a remove decision. `bulk-remove-unresolved` marks every unresolved
review record for removal and sets `bulk_removed=true`; this records that removal
was done in bulk without individual review. Bind each record to SHA-256 of the
raw prompt and response bytes joined with a NUL separator; changing either text
invalidates that decision. The local review file may include candidate text, but
must remain in an ignored directory and never be committed. The audit fails if a
flag is unresolved or a row marked remove is still present in the input.

The separate run manifest records hashes, tool and method versions,
normalization, thresholds, input and benchmark checksums, git provenance,
counts, and reviewed/removed IDs without raw text. Its status is `calibration`,
`passed`, or `failed`; only a `passed` manifest using method
`truthfulqa-leakage-v1`, the pinned TruthfulQA hash, and the approved 0.6
threshold can authorize training, and only when the training file hash matches.
Word-based matching cannot
reliably detect paraphrases, so a passing lexical audit is not proof that the
data is free of semantic overlap.

The calibration pools are not the E1 dataset. No training examples have been
assembled, and the final E1 audit has not been run; calibration does not prove
the future training set clean.
