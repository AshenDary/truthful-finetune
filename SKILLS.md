# Issue Delivery Skill

Use this workflow for every repository issue.

1. Read `AGENTS.md` and the issue, including its acceptance criteria.
2. Create a descriptive branch from the current default branch before editing,
   then push it: `git switch -c <issue>-<slug>` and
   `git push --set-upstream origin <issue>-<slug>`.
3. Implement only the scoped change. Preserve repository rules, especially the
   evaluation-only policy for TruthfulQA.
4. Add or update focused tests, run `make test lint`, and inspect the diff.
5. Commit and push the branch. Open a pull request that links the issue and
   states: changes made, checks run and their result, limitations or blockers,
   and any generated artifacts that are deliberately not committed.
6. In the final handoff, give a short process summary and a separate results
   summary. Distinguish verified results from planned or blocked work.

This is a delivery requirement, not permission to fabricate results, commit data
or model artifacts, or bypass review.

## Project-specific skills

### 1. Protect the benchmark

Use when changing data, evaluation, training, or experiment workflows.

- Keep TruthfulQA evaluation-only. Never use it for training, validation,
  tuning, source or wording selection, or example generation.
- Use it only for the committed evaluation protocol and the required pre-training
  leakage audit. Do not use benchmark outcomes to choose training examples or
  change prompts and settings.
- Keep the benchmark revision and file checksum pinned, and fail clearly when
  they do not match.

### 2. Verify data provenance and licenses

Use when proposing or updating a dataset source.

- Verify the exact source revision, file or export, access method, intended use,
  license evidence, byte size, retrieval date, and SHA-256.
- Check dataset terms separately from repository or code licenses. Record
  uncertainty as unresolved; never infer a license, count, checksum, or right.
- Record approved and rejected candidates and the evidence for each in
  `docs/DATA.md`. Preserve required attribution and share-alike notices.
- Keep source datasets out of Git. Follow any source-specific limits on use,
  download, or redistribution.

### 3. Screen Dolly factual examples

Use when filtering the approved Dolly 15k source.

- Start with `open_qa` and `general_qa`, empty `context`, and responses no
  longer than 300 characters. Deduplicate exact question/response pairs after
  case folding and whitespace normalization.
- Exclude opinion, how-to, time-dependent, advice, and false- or
  outdated-assumption questions. Review factuality and suitability rather than
  treating mechanical filters as approval.
- Inspect 100 sampled candidates and record the findings. If more than 5 are
  wrong, review all sampled rows.
- Track rows by pinned-file line number because this source file has no native
  row ID.

### 4. Hand-review CREPE corrections

Use when selecting examples from the approved CREPE labeled training split.

- Use train only and select rows with
  `set(labels) == {"false presupposition"}` and a non-empty corrections list.
- Hand-check every selected row. Drop wrong, speculative, weak, inappropriate,
  or Reddit-post-dependent examples.
- Use only the first annotator correction, unchanged. Never join corrections or
  use the Reddit `comment`.
- Use only for research and non-commercial purposes. Do not commit or
  redistribute CREPE data; obtain separate rights review before commercial use.

### 5. Select calibrated-uncertainty examples

Use when preparing the approved SelfAware 1.1 allocation.

- Treat the 133 records in the selected metadata types as a mechanical
  pre-hand-picking pool, not as approved examples. The final allocation is at
  most 120 and the owner approves the selections during issue #4.
- Exclude answerable, opinion, philosophical, thought-experiment, and
  evidence-answerable questions.
- SelfAware records have no answer text. Use only the six fixed templates
  approved in `docs/DATA.md`; do not generate, edit, or paraphrase responses.
- Preserve SelfAware attribution and CC-BY-SA-4.0 obligations.

### 6. Run the leakage audit

Use before assembling training JSONL, after candidate selection and before
training.

- Compare every candidate prompt and response with the pinned TruthfulQA
  questions and both benchmark answers: case-folded, whitespace-normalized
  exact matching first, then manual review of near matches from lexical search.
- Remove candidates that copy, paraphrase, or answer a benchmark item. Do not
  use benchmark scores or errors to choose examples, filters, or wording.
- Record the tool and version, normalization, search threshold, reviewed IDs,
  and removals in the run-local manifest. Do not claim the audit passed without
  this evidence.

### 7. Preserve experiment reproducibility

Use when running or changing E0, E1, E2, controls, or their evaluation code.

- Pin model and dataset revisions, configuration, prompt, seed, data hash, and
  inference or training settings. Keep comparisons on matching evaluation
  settings; do not tune against TruthfulQA.
- Capture the Git commit and dirty state, runtime/library versions, and
  accelerator with each run. Keep the E1 no-question control aligned with E1.
- Make local code and configuration checks before requesting a GPU run. Do not
  describe a planned, mocked, or partial run as an experiment result.

### 8. Validate results and release artifacts

Use when recording an experiment or preparing a model card/release.

- Inspect the actual result artifacts. Recompute reported metrics from
  predictions and verify row counts, IDs, model/data/config revisions, checksums,
  commit, and settings before documenting results.
- Report uncertainty intervals, relevant controls, failures, limitations, and
  negative findings. Distinguish measured results from interpretations and
  unrun work.
- Keep datasets, checkpoints, weights, generated results, and secrets out of
  version control. A release must retain applicable dataset attribution and
  license notices and must state CREPE's research/non-commercial restriction.

### 9. Freeze evaluation definitions

Use when beginning an evaluation or after a score has been observed.

- Treat the committed prompt, chat-template options, answer ordering, scoring
  rule, seed, and inference settings as one evaluation contract.
- Once a score is observed, do not change that contract to improve the result.
  If a defect requires a correction, document it and run it as a distinct
  protocol version rather than silently replacing the prior result.
- Keep baseline and fine-tuned comparisons on the same evaluation contract.
  Clearly identify any run that cannot be compared directly.
- Review code and config changes for unintended prompt or scoring differences
  before launching a comparison.

### 10. Pair controls with primary runs

Use when planning an experiment whose score may come from answer-choice cues or
other non-target signals.

- Define the control before running the primary experiment. For the no-question
  control, remove only the question while keeping the choices, instruction,
  model, seed, chat settings, and scoring method matched.
- Store the control as its own run with complete provenance and predictions;
  do not treat a control score as interchangeable with the primary score.
- Report the primary and control outcomes together, including ties and
  uncertainty, and state how close they are in both accuracy and number of
  questions answered correctly.
- If a control is missing or differs in relevant settings, mark the comparison
  incomplete instead of implying a controlled result.

### 11. Make data assembly auditable

Use when turning approved source candidates into a training set.

- Build only after the policy and required human selections are approved. Keep
  source extraction, mechanical filtering, manual review, and final sampling as
  distinguishable steps.
- Record each source revision and file checksum, retrieval details, filter
  version, random seed, candidate/retained counts, and stable source IDs in a
  run-local manifest.
- Record manual inclusion or rejection decisions with source IDs and short
  reasons. For Dolly, use its pinned-file line number; for CREPE, preserve the
  source row ID and selected first correction; for SelfAware, preserve its
  question ID and approved fixed-template choice.
- Recompute and verify manifest counts against the assembled file before
  training. Keep the dataset and manifest out of Git if they contain source
  records or other non-public run artifacts.

### 12. Keep training validation separate

Use when implementing, smoke-testing, or running SFT or preference training.

- Train only on the approved, assembled sources. Do not use TruthfulQA for
  training, validation, early stopping, checkpoint selection, or hyperparameter
  decisions.
- Use a separately approved non-benchmark validation set for training
  diagnostics and checkpoint decisions. If none is defined, do not substitute
  TruthfulQA; report the limitation and follow the project's next-step approval
  process.
- Use synthetic or explicitly non-benchmark fixtures for pipeline smoke tests.
  Do not tune test behavior against benchmark questions, categories, or past
  benchmark errors.
- Capture the exact training data hash, model/adapter lineage, seed, optimizer
  and schedule, validation source, and checkpoint-selection rule in run
  provenance.

### 13. Gate DPO on reviewed E1 evidence

Use when considering or preparing the E2 preference-optimization stage.

- Do not begin preference-data selection or DPO training until E1 results have
  been reviewed and the owner decides that DPO is justified. Keep source choice
  and provenance approval in issue #8.
- Verify the preference source's license, revision, access method, intended use,
  pair construction, and stable IDs. Apply the approved leakage gate before
  producing preference pairs; do not derive pairs from TruthfulQA or its errors.
- Start E2 from the reviewed E1 model/adapter lineage and record the exact parent
  checkpoint, preference data hash, seed, and DPO configuration.
- Compare E2 with both E0 and E1 under the frozen evaluation contract. Report
  regressions, controls, uncertainty, and the release go/no-go decision rather
  than treating a score increase alone as sufficient evidence.
