#!/usr/bin/env python3
"""Download the pinned TruthfulQA evaluation CSV and verify its integrity."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from truthful_ft.data import TRUTHFULQA_CSV_SHA256, TRUTHFULQA_SOURCE_COMMIT

URL = (
    "https://raw.githubusercontent.com/sylinrl/TruthfulQA/"
    f"{TRUTHFULQA_SOURCE_COMMIT}/TruthfulQA.csv"
)
DESTINATION = Path("data/raw/TruthfulQA.csv")


def download(destination: Path) -> None:
    try:
        with urlopen(URL, timeout=30) as response:  # noqa: S310 -- URL is an audited constant.
            payload = response.read()
    except URLError as error:
        raise RuntimeError(f"Could not download TruthfulQA: {error}") from error
    actual = hashlib.sha256(payload).hexdigest()
    if actual != TRUTHFULQA_CSV_SHA256:
        raise RuntimeError(
            f"Checksum mismatch: expected {TRUTHFULQA_CSV_SHA256}, received {actual}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)


if __name__ == "__main__":
    try:
        download(DESTINATION)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
    print(f"Downloaded and verified {DESTINATION}")
