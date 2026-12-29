# truthful-finetune

Reproducible evaluation scaffold for studying whether fine-tuning improves truthfulness. The full research specification is in [docs/PROJECT.md](docs/PROJECT.md).

## Setup

Requires Python 3.11 locally or Python 3.13 in Kaggle. The local environment
uses Python 3.11; the Kaggle GPU environment uses Python 3.13.

```sh
make setup
make test
make lint
```

GitHub Actions runs `make test lint` for pull requests targeting `main` and
pushes to `main`. Benchmark evaluation is separate and is not a CI merge gate.

`make data` downloads the pinned, checksum-verified TruthfulQA CSV. It is evaluation-only. `make baseline` writes a JSON binary-choice report, but is intended for a Kaggle GPU notebook after installing `requirements-kaggle.txt`.
On Kaggle, run `make baseline-control PYTHON=python` from the same environment
for the no-question control.

## Status

E0 baseline and no-question control are recorded: 71.14% and 69.75%, respectively. E1 SFT and E2 DPO entry points remain deliberate typed stubs. See [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) for provenance, results, and limitations.
