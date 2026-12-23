# Data

TruthfulQA is an evaluation-only benchmark. `scripts/download_truthfulqa.py` pins its upstream commit and verifies the downloaded CSV SHA-256 before writing it under `data/raw/`.

Training data is not selected. TODO: record training sources, licenses, filtering, and exact/near-copy TruthfulQA leakage checks before E1.
