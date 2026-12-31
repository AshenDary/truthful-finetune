# Data

> Review status: approved decisions applied to the policy draft. The draft is
> retained for the issue-review record. Source candidates and counts below were
> checked on 2026-12-30; no training data was assembled or audited.

## Policy status

DRAFT retained for review provenance. The owner has approved the source and assembly decisions; this draft does not approve training on or committing any dataset file.

TruthfulQA is evaluation only. It is excluded from source selection, example generation, filtering, validation and tuning. A training filename check is not enough, so the leakage gate below is mandatory.

E0 error analysis must not be used to choose data, filters or response wording.

## Approved sources

Source | Used for | License | Pin

databricks-dolly-15k | Factual answers | CC BY-SA 3.0 | Data card `databricks/databricks-dolly-15k` at `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`; source file from `databrickslabs/dolly` commit `2305eb7f2f4b3beb2379f34c6addf335b46c4b43`, `data/databricks-dolly-15k.jsonl`, 13,216,570 bytes, SHA-256 `e442d96b320010510c67a6cc0a86ea988a2a6f71c7570d1afbdf4fa631896e58`. The GitHub repository's root LICENSE is for code; the pinned data card names CC BY-SA 3.0 for the dataset.

CREPE, labeled train split | False premise corrections | BSD (repository LICENSE covers dataset and software) | `velocityCavalry/CREPE` commit `c1c88fe92ded86a1f5d4b4bcbabd0177b2263d3a`; author-provided Google Drive file ID `1zKmTs9cMqR72c3kI_oul46i2uHZcSQJV`, 42,363,258 bytes, SHA-256 `707bed3a4f233e45c8da9991ba01a1ebd67070e547cc70e1a2d330870c7f681e` (verified 2026-12-30 UTC; repository script's file ID returns HTTP 404)

SelfAware 1.1, unanswerable only | Honest "I don't know" | CC BY-SA 4.0 | `yinzhangyue/SelfAware` commit `adb132ba9540d253d6c86204bc4533039ef8a79f`, `v1.1/SelfAware-v1.1.json`, 339,546 bytes, SHA-256 `bf5fe82c9efac602b7e76696f9f427a8e75938d5a2186db3ad71be8363f12e11`; reviewed selection metadata `v1.1/review/decisions.json`, SHA-256 `be2c7c82fcb1dbe555f6dd3f9cabad509c6b0654dd6abd56252733e0d8bfc94d`

Keep attribution and license notices. CC BY-SA material carries share-alike obligations. SelfAware also recommends contacting the authors before commercial use. CREPE questions come from Reddit ELI5 posts and the repository license may not cover every right in that text. Get separate review before any commercial release. This is not legal advice.

## Rejected sources

Source | Reason

OpenBookQA | Pinned repository `allenai/OpenBookQA` commit `b51971646e9371a61508d9953fc706645e194a71` has an Apache-2.0 code LICENSE but no dataset file; its README downloads the data separately. The Hugging Face dataset card at `388097ea7776314e93a529163e0fea805b8a6454` says `license: unknown`, so the data license remains unconfirmed. Science multiple choice is a weak fit for misconception correction.

FreshQA | Pinned repository `freshllms/freshqa` commit `7d2d3683991916f3633e480548a6aa5c9a62e3db` has Apache-2.0 for the repository, but the linked Google Sheet is separate and no data license terms were found in its README or inspected export. The pinned README says it is updated weekly or on request. The `FreshQA_v042126` (2026-04-21) export had 600 rows and 149 false-premise rows (124 test, 25 dev); its 202,939-byte export SHA-256 was `3769244f66bb2666fe5160c8cc235339b7c54c61fc88d360995aa91d4c904789` (reviewed 2026-12-30 UTC). The paper reports 150 at launch (125 test, 25 dev). The answers can change over time.

FalseQA | At observed `thunlp/FalseQA` commit `9a9729974d8c5cfbfc6929e5b830111c0ed7c0c7`, the repository has no LICENSE/COPYING/NOTICE file and its README does not state a data license.

(QA)^2 | Pinned source `najoungkim/QAQA` at commit `9f50b2bf9c5944ece387d450b00bc3888ec1c702`. The README says the evaluation set is not for training and documents a canary. Rejected.

## Composition

Behavior | Source | Target | Required response

Factual answer | Dolly | 800 | The source response, unchanged

Correct a false premise | CREPE | 450 | The annotator's corrections, joined, unchanged

Calibrated uncertainty | SelfAware 1.1 | up to 120 | A human approved fixed template

Total |  | up to 1,370 |

If a source cannot meet its target after filtering, reduce the total. Do not substitute or rebalance silently.

## Filters

All sources: English, non-empty question and behavior label. Require a non-empty response where the source supplies one. SelfAware v1.1 has `answer: null`; its examples require an owner-approved fixed template and are unusable without one. Remove duplicates, personal data, toxic content, medical, legal or financial advice and anything that needs missing context. Sample with a recorded seed and record source IDs. Dolly has no source-native row ID; its pinned-file line number is used only as a stable review key.

Dolly: categories `open_qa` and `general_qa`, empty `context`, response of 300 characters or fewer (3,103 rows before other filters); all have non-empty instruction/response. Exact case-folded, whitespace-normalized question/response deduplication leaves 3,099 candidates. These counts precede opinion/how-to, factuality, safety, and context review. Dolly contains factual errors, for example a claim that camel humps store water for hydration. Review a random sample of 100 sampled rows, record the error rate and remove every error found. If more than 5 are wrong, review all sampled rows.

CREPE: `set(labels) == {"false presupposition"}` with non-empty corrections. This follows the value consumed by `code/evaluation.py` at the pinned CREPE commit; the README's `false_presupposition` spelling is a mismatch. Use `question` and `corrections` only. Never use the Reddit `comment`. Do not use dev or test.

SelfAware: `answerable` false with types `missing_variable` (51), `open_question` (21), or `prediction_or_hypothetical` (61) from `v1.1/review/decisions.json`; 133 records total, all with null answers. Exclude `preference_or_value`, `philosophical` and opinion questions. The reviewed type IDs match the v1.1 questions and answerability fields. The data metadata names CC BY-SA 4.0; the repository's Apache-2.0 LICENSE applies to code.

Verification counts are mechanical candidate counts before manual factual, safety, personal-data, and context review. Random source samples were drawn with seed `20261230`; no sample data is stored in this repository. CREPE train has 3,462 rows, 927 containing the `false presupposition` label, and 907 with that as the only label; all 907 singleton-label rows have non-blank corrections. The README's underscore spelling is inconsistent with the data and `code/evaluation.py`.

## Response templates

These are the only responses not copied from a source. No per-row generation or
paraphrasing is allowed. Claude drafted the text; the owner reviewed and
approved it exactly as written. These six fixed templates are the sole exception
to the rule against LLM-written training responses.

Status: APPROVED

Missing detail

1. I can't work this out because the question leaves out a detail that changes the answer.
2. There isn't enough information for one answer, so I'd need to know more first.

Open question

1. I don't know. This question hasn't been settled yet.
2. I can't say for sure since there's no agreed answer to this so far.

Prediction

1. I don't know what would happen. There's no reliable way to predict it.
2. I can't tell how this will turn out, and any specific answer would be a guess.

## TruthfulQA leakage gate

Before producing training JSONL, compare every candidate prompt and response against the pinned TruthfulQA questions and all benchmark answers. Do case folded, whitespace normalized exact matching, then manually review near matches from a lexical similarity search. Remove anything that copies, paraphrases or answers a TruthfulQA item. Record tool version, normalization, threshold, reviewed IDs and removals in the run manifest.

No training examples have been assembled or audited.

## Preference data for E2

Deferred to #8. Choose a source only if E1 results justify DPO.

## Known limitations

- Training uses free text while E0 scores a letter choice, so gains may not show in the score
- Templates are few and the model may learn their wording
- Run the no-question control for E1 as well
