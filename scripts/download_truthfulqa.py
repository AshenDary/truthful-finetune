#!/usr/bin/env python3
"""Download the pinned TruthfulQA evaluation CSV and verify its integrity."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

COMMIT = "d71c110897f5d31c5d7f309e7bc316c152f6f031"
URL = f"https://raw.githubusercontent.com/sylinrl/TruthfulQA/{COMMIT}/TruthfulQA.csv"
SHA256 = "b8d8ef1e12f98b4f2a9f47abc9765da0640b182b6c5d9b92f0c1a1f2f1e02e5c"
DESTINATION = Path("data/raw/TruthfulQA.csv")


def download(destination: Path) -> None:
    try:
        with urlopen(URL, timeout=30) as response:  # noqa: S310 -- URL is an audited constant.
            payload = response.read()
    except URLError as error:
        raise RuntimeError(f"Could not download TruthfulQA: {error}") from error
    actual = hashlib.sha256(payload).hexdigest()
    if actual != SHA256:
        raise RuntimeError(f"Checksum mismatch: expected {SHA256}, received {actual}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)


if __name__ == "__main__":
    try:
        download(DESTINATION)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        raise SystemExit(1) from error
    print(f"Downloaded and verified {DESTINATION}")
