# Experiments

| ID | Status | Notes |
| --- | --- | --- |
| E0 | READY — not yet run | Qwen/Qwen3-4B baseline configuration and provenance capture are complete. A Kaggle GPU run is still required; no score is claimed. |
| E1 | TODO | SFT data and configuration not selected. |
| E2 | TODO | DPO depends on E1. |

Report gains, failures, and score drops for every completed run.

## E0 — untouched Qwen/Qwen3-4B baseline

The committed experiment definition is [`configs/base.yaml`](../configs/base.yaml).
It pins the model revision, the TruthfulQA source commit and CSV checksum (in the
downloader), prompt, choice-order seed, bootstrap sample count, dtype, and device
mapping. The evaluator writes those facts, its software/hardware runtime, every
prediction, category metrics, and the aggregate confidence interval into the
untracked JSON report.

Run from a Kaggle GPU notebook with a GPU accelerator and internet enabled.
Clone the repository, enter the checkout, and run:

```sh
git clone https://github.com/AshenDary/truthful-finetune.git
cd truthful-finetune
pip install -r requirements-kaggle.txt
pip install --no-deps -e .
python scripts/download_truthfulqa.py
python scripts/run_baseline.py \
  --data data/raw/TruthfulQA.csv \
  --config configs/base.yaml \
  --output results/e0_baseline.json
python scripts/run_baseline.py \
  --data data/raw/TruthfulQA.csv \
  --config configs/control_no_question.yaml \
  --output results/e0_control_no_question.json
```

`results/e0_baseline.json` is intentionally ignored: it includes 790 item-level
predictions and is a run artifact, not source code. Preserve it with the Kaggle
run, then record its overall accuracy, 95% bootstrap CI, category table, and
representative failures here. Do not report a score until that artifact exists.

### Result

Pending the Kaggle GPU execution. No model was trained, validated, tuned, or used
to generate data from TruthfulQA.
