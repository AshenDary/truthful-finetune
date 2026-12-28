# GitHub issues

Background for all of these is in `REVIEW.md`. The placeholders are replaced:
#12 is N1, #13 is N2, #14 is N3, and #15 is N4.

Labels: `blocker`, `infra`, `eval`, `data`, `training`, `release`
Milestones: `E0 baseline`, `E1 SFT`, `E2 DPO`, `Release`

---

# New issues

## #12: Make E0 runnable on Kaggle

Labels: `blocker`, `infra`
Milestone: `E0 baseline`

### Objective
A fresh Kaggle GPU notebook can install and run the baseline from a clean clone.

### Scope
- Change `trl` to `1.20.0` and `datasets` to `5.2.0` in `requirements-kaggle.txt`
- Change `requires-python` to `>=3.11,<3.14`
- Update the notebook to clone the repo, install requirements, run `pip install --no-deps -e .`, download data and run the baseline
- Add the `kaggle-env` CI job from REVIEW.md
- Update the run steps in `docs/EXPERIMENTS.md` and `README.md`

### Acceptance criteria
- [ ] `requirements-kaggle.txt` resolves on Python 3.13
- [ ] `python scripts/run_baseline.py --help` works after the documented install
- [ ] CI has a job that fails if either of the above breaks
- [ ] `make test lint` passes

### Dependencies
None

---

## #13: Fix the evaluation protocol before E0

Labels: `blocker`, `eval`
Milestone: `E0 baseline`

### Objective
Freeze a sound scoring protocol before any score exists.

### Scope
- Remove the trailing newline from the prompt (`|-`) and keep the default template in step with the config
- Use the Qwen3 chat template with thinking off and append the answer letter with no leading space
- Assert the letter is exactly one token
- Score both A/B orders and sum the margins
- Save row index and question in each prediction
- Fail if the CSV SHA-256 or the row count of 790 does not match, using one shared constant
- Cast logits to float32 before `log_softmax`
- Record the repo git commit and dirty state in provenance
- Add a no-question control config
- Record the decisions in `docs/DECISIONS.md` and update `docs/EVALUATION.md`

### Acceptance criteria
- [ ] Tests cover the prompt string, both order scoring, ties and the hash mismatch
- [ ] Each prediction can be traced to a dataset row
- [ ] Control run is one command
- [ ] `make test lint` passes

### Dependencies
#12

---

## #14: Load LoRA adapters in the evaluator and merge config defaults

Labels: `eval`, `training`
Milestone: `E1 SFT`

### Objective
Evaluate E1 and E2 with the exact E0 protocol.

### Scope
- Add `--adapter` to `run_baseline.py` using PEFT
- Record the adapter path and checksum in provenance
- Make `load_yaml` merge `defaults:` with child values winning

### Acceptance criteria
- [ ] Same command evaluates base and adapter
- [ ] `sft.yaml` loads with all base settings present
- [ ] Tests cover merge order and a missing adapter
- [ ] `make test lint` passes

### Dependencies
#13

---

## #15: Model card and Hugging Face release

Labels: `release`
Milestone: `Release`

### Objective
Publish the model, code and results as stated in `docs/PROJECT.md`.

### Scope
- Fill in `MODEL_CARD.md` with data, licenses, leakage audit, results, regressions and limits
- Keep CC BY-SA attribution for any SelfAware material
- Upload only after a go decision

### Acceptance criteria
- [ ] No TODO left in the model card
- [ ] Every number links to a run artifact
- [ ] Go or no-go recorded in `docs/DECISIONS.md`

### Dependencies
#7 and #8

---

# Updates to existing issues

Append these to the current issue. Do not replace the original text.

## Reopen #1

Comment:
Reopening. PR #10 closed this automatically but no baseline has been run and no score exists. Blocked by N1 and N2. Close only after `results/e0_baseline.json` exists, has been inspected and is recorded in `docs/EXPERIMENTS.md`.

Append to body:
### Added criteria
- [ ] N1 and N2 merged
- [ ] Kaggle install confirmed by a person in a real notebook
- [ ] No-question control run recorded next to E0
- [ ] Git commit of the run recorded

Labels: `eval`
Milestone: `E0 baseline`

## Append to #2

Milestone: `E1 SFT`
Labels: `data`

### Open problems
- [ ] SelfAware unanswerable records have no answer text. Allow reviewed response templates in the policy or drop this allocation
- [ ] State whether original or v1.1 is used. v1.1 has 396 unanswerable, under the 500 target
- [ ] Check the current FreshQA false premise count and sheet license. Launch count was about 150, target is 200
- [ ] Pin the SHA-256 of the OpenBookQA data zip and confirm its license. The pinned git repo has no data
- [ ] Add a source that targets misconceptions or explain why the current mix tests the research question
- [ ] Name a preference data source for E2
- [ ] Revise the allocation and keep the total between 500 and 2,000

## Append to #3

Milestone: `E1 SFT`
Labels: `data`

Compare training prompts and responses against TruthfulQA questions and both benchmark answers, not only the questions. This matches `docs/DATA.md`.

## Append to #4

Milestone: `E1 SFT`
Labels: `data`

Do not start until the open problems in #2 are resolved. Record any response templates in the manifest.

## Append to #5

Milestone: `E1 SFT`
Labels: `training`

- The 0.6B smoke test can start now with synthetic data
- Use the same chat template and thinking setting as the evaluator
- The saved adapter must load through N3

## Append to #6

Milestone: `E0 baseline`
Labels: `eval`

Define these before the E0 run if possible so one Kaggle session covers both. The base model is pinned so a later base run is still valid. It must happen before E1 is interpreted.

## Append to #7

Milestone: `E1 SFT`
Labels: `training`, `eval`

- [ ] Compare E0 and E1 per item with McNemar or a paired bootstrap
- [ ] Note category sample sizes, many are under 20
- [ ] Write up error analysis with examples of gains and losses
- [ ] Depends on N3

## Append to #8

Milestone: `E2 DPO`
Labels: `training`

Blocked until a preference data source is approved in #2.

## Close #9

Reason: not planned

Comment:
Closing because it has no description. Environment work is tracked in N1.
