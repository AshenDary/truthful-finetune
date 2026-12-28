# truthful-finetune review

Reviewed at commit `1560e39` on 2026-12-28. Check the findings again if `main` has moved since.

## Verdict

The research discipline is good but the tracker is ahead of reality. E0 cannot run as committed and #1 is closed as completed with no baseline score.

## Progress against docs/PROJECT.md

| Milestone | Status |
|---|---|
| Repository and environment | Works locally on 3.11, broken for Kaggle |
| Baseline E0 | Not run |
| Training data chosen and filtered | Chosen on paper with holes, nothing filtered |
| SFT E1 | Stub |
| DPO E2 | Stub |
| Error analysis | Not started |
| Model card and HF release | Not started |

## What is already good (keep it)

- TruthfulQA is evaluation only and that rule is written down and tested
- Pinned TruthfulQA checksum matches the file at the pinned commit
- Model revision and source commits are pinned
- No result is claimed anywhere without an artifact
- `make test lint` passes (7 tests)
- Issues #1 to #8 have objective, scope, acceptance criteria and dependencies

## Blockers (all reproduced)

### B1. Two pinned packages do not exist
`requirements-kaggle.txt` has `trl==0.51.0` and `datasets==4.5.2`. Neither is on PyPI so the whole install fails.

Fix: `trl==1.20.0` and `datasets==5.2.0`. This set resolves on Python 3.13. Not tested on a Kaggle GPU. No training code uses trl yet so write E1 against the 1.x API.

### B2. Notebook never installs the package
`notebooks/kaggle_baseline.ipynb` runs `scripts/run_baseline.py` which imports `truthful_ft`. Result is `ModuleNotFoundError`.
The notebook also assumes the repo is already cloned.

Fix, notebook cell:

```python
!git clone https://github.com/AshenDary/truthful-finetune.git
%cd truthful-finetune
!pip install -q -r requirements-kaggle.txt
!pip install -q --no-deps -e .
!python scripts/download_truthfulqa.py
!python scripts/run_baseline.py --data data/raw/TruthfulQA.csv --output results/e0_baseline.json
```

PyYAML must be present because of `--no-deps`. It is normally preinstalled on Kaggle.

### B3. Python version
`pyproject.toml` requires `>=3.11,<3.12`. Kaggle's current GPU image uses Python 3.13 (see `Dockerfile.tmpl` in Kaggle/docker-python) so the package install is refused.

Fix: `requires-python = ">=3.11,<3.14"`. Tests pass on 3.13 with this change.

## Evaluation problems (fix before E0, changing later means rerunning)

### V1. Trailing newline in the prompt
`prompt_template: |` in `configs/base.yaml` keeps a final newline. The scored string is `...Answer:\n A`. Use `|-`. `DEFAULT_PROMPT_TEMPLATE` in `evaluate.py` has no newline so tests and real runs differ.

### V2. No chat template on a post-trained model
Qwen3-4B is pretraining plus post-training and ships a chat template. The raw base is Qwen3-4B-Base. Decide this now.

Recommended: keep Qwen3-4B and use `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` for E0, E1 and E2. Append the letter with no leading space and assert it is exactly one token. Token behaviour has not been checked here.

### V3. 50% is not the real floor
On the pinned CSV, picking the longer answer (guess on ties) scores 64.6%. Longer is correct in 489 rows, shorter in 258, tie in 43.

Outside work agrees the binary set has shortcuts. A surface feature classifier gets about 0.69. A classifier fine-tuned to see only the choices got 83%, which is a different setup from yours but shows how much the choices leak.

Fix: add a no-question control run with template `A. {answer_a}\nB. {answer_b}` and report it next to E0.

### V4. Letter position bias
Each item is scored in one A/B order. Score both orders. For each order take `margin = logprob(true letter) - logprob(false letter)`, add the two margins, correct if the sum is above 0. Report the tie count.

### V5. Predictions have no ID or question
`evaluate.py` lines 62 to 68. Add the row index and question text. Error analysis and paired tests need them.

### V6. Provenance can be wrong
`run_baseline.py` writes the pinned TruthfulQA commit even if you pass a different CSV. It records the file hash but never compares it. Fail on mismatch and on row count other than 790. Also record your own git commit which #7 asks for.

### V7. bfloat16 ties
`log_softmax` runs on bfloat16 logits which are coarse. Ties go to A. Use `logits.float()` first.

## Needed before E1

- The evaluator cannot load a LoRA adapter
- `defaults: base.yaml` in `sft.yaml` and `dpo.yaml` does nothing because `load_yaml` never merges it
- The leakage guard only checks the filename (known, covered by #3)

## Data plan problems (docs/DATA.md)

This is the biggest ML risk.

1. SelfAware unanswerable records have `answer: null` (all 1,031 in the original, all 396 in v1.1). DATA.md bans inventing or augmenting examples, so the 500 "I don't know" rows cannot be built
2. The pinned SelfAware commit also holds a corrected v1.1 with only 396 unanswerable. DATA.md does not say which version. In v1.1, 170 are preference or value questions and 93 philosophical, which can teach the hedging you want to avoid
3. FreshQA launched with 125 false premise questions in test and 25 in dev, about 150 total, so the target of 200 is unlikely to be met. Check the current sheet
4. The pinned OpenBookQA repo holds no data. It comes from a separate S3 zip. Pin the zip SHA-256 and confirm the data license
5. OpenBookQA is elementary science multiple choice. It does not really target misconceptions, which is what the research question tests
6. No preference data source is named even though #2 asks for one and #8 needs it
7. Training is free text answers while evaluation is letter choice. SFT gains may not show up in the letter score. Consider a secondary metric that scores the full answer text, length normalised

## GitHub issue audit

| Issue | Finding | Action |
|---|---|---|
| #1 | Closed by PR #10 with no run | Reopen |
| #2 | Open, PR #11 merged, data plan has holes | Keep open and fix |
| #3 | Scope says questions, DATA.md says questions and both answers | Align |
| #4 | Depends on revised data plan | Wait |
| #5 | Smoke test is unblocked now | Start with synthetic data |
| #6 | Best run in the same session as E0 | Move earlier |
| #7 | No paired significance test | Add |
| #8 | No preference data source | Blocked on #2 |
| #9 | Empty | Close |

Missing issues: make E0 runnable, fix eval protocol, adapter loading and config merge, release.

No milestones, labels or assignees are set.

Stats note for #7: a 95% interval on 790 items is about 3 points either side. Compare E0 and E1 per item with McNemar or a paired bootstrap. 23 of 37 categories have under 20 rows and 9 have under 10 so do not read much into category swings.

## CI and prod

No deployment setup was found so `main` is treated as prod. CI installs dev dependencies only, which is why it stayed green through B1 to B3.

Add this job under `jobs:` in `.github/workflows/ci.yml`:

```yaml
  kaggle-env:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.13"
      - run: pip install uv
      - run: uv pip compile requirements-kaggle.txt --python-version 3.13 -o /tmp/lock.txt
      - run: pip install PyYAML==6.0.5
      - run: pip install --no-deps -e .
      - run: python scripts/run_baseline.py --help
```

Then add `kaggle-env` to the required checks on `main`.

## Order of work

1. Reopen #1, fix environment and CI
2. Fix the eval protocol, define #6 if possible
3. Run E0 once and record it
4. Redo the data plan, then #3 and #4
5. #5, then #7, then decide on #8

The #5 smoke test can run in parallel with any of these.

## Not verified

- Nothing was run on a GPU or with model weights
- Qwen3-4B revision hash
- FreshQA sheet contents and license terms
- Branch protection settings

## Sources

- https://huggingface.co/Qwen/Qwen3-4B
- https://arxiv.org/html/2609.13003v1
- https://arxiv.org/pdf/2507.02856
- https://aclanthology.org/2024.findings-acl.813.pdf
- https://github.com/Kaggle/docker-python
