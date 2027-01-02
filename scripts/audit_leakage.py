#!/usr/bin/env python3
"""Calibrate or run the local TruthfulQA leakage audit."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from truthful_ft.calibration import (  # noqa: E402
    build_calibration_pools,
    bulk_remove_review_file,
    combined_source_sha256,
    run_calibration,
)
from truthful_ft.data import reject_truthfulqa_training_data  # noqa: E402
from truthful_ft.leakage import (  # noqa: E402
    AuditCandidate,
    BenchmarkIndex,
    find_leakage_flags,
    load_benchmark_index,
    merge_review_records,
    read_review_file,
    removed_review_keys,
    resolve_review_decisions,
    review_key,
    write_review_file,
)
from truthful_ft.manifest import (  # noqa: E402
    APPROVED_LEAKAGE_THRESHOLD,
    METHOD_VERSION,
    NORMALIZATION_DESCRIPTION,
    TOOL_VERSION,
    AuditManifest,
    file_sha256,
    read_manifest,
    write_manifest,
)
from truthful_ft.training_data import validate_training_jsonl  # noqa: E402

DEFAULT_TRUTHFULQA = ROOT / "data/raw/TruthfulQA.csv"
DEFAULT_DOLLY = ROOT / "data/raw/databricks-dolly-15k.jsonl"
DEFAULT_CREPE = ROOT / "data/raw/labeled_CREPE.zip"
DEFAULT_SELFAWARE = ROOT / "data/raw/SelfAware-v1.1.json"
DEFAULT_SELFAWARE_DECISIONS = ROOT / "data/raw/SelfAware-v1.1-decisions.json"
DEFAULT_REVIEW = ROOT / "data/processed/leakage-review.jsonl"
DEFAULT_CALIBRATION_REPORT = ROOT / "results/leakage-calibration.json"
DEFAULT_CALIBRATION_MANIFEST = ROOT / "results/leakage-calibration-manifest.json"


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.handler(args)
    except (
        OSError,
        ValueError,
        subprocess.CalledProcessError,
        zipfile.BadZipFile,
    ) as error:
        parser.error(str(error))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    calibrate = commands.add_parser(
        "calibrate", help="build approved temporary pools and compare thresholds"
    )
    calibrate.add_argument("--truthfulqa", type=Path, default=DEFAULT_TRUTHFULQA)
    calibrate.add_argument("--dolly", type=Path, default=DEFAULT_DOLLY)
    calibrate.add_argument("--crepe-archive", type=Path, default=DEFAULT_CREPE)
    calibrate.add_argument("--selfaware", type=Path, default=DEFAULT_SELFAWARE)
    calibrate.add_argument(
        "--selfaware-decisions", type=Path, default=DEFAULT_SELFAWARE_DECISIONS
    )
    calibrate.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.6, 0.7, 0.8, 0.9],
    )
    calibrate.add_argument("--review-out", type=Path, default=DEFAULT_REVIEW)
    calibrate.add_argument(
        "--report-out", type=Path, default=DEFAULT_CALIBRATION_REPORT
    )
    calibrate.add_argument(
        "--manifest-out", type=Path, default=DEFAULT_CALIBRATION_MANIFEST
    )
    calibrate.set_defaults(handler=run_calibration_command)

    audit = commands.add_parser("audit", help="audit a versioned training JSONL")
    audit.add_argument("--input", type=Path, required=True)
    audit.add_argument("--truthfulqa", type=Path, default=DEFAULT_TRUTHFULQA)
    audit.add_argument(
        "--threshold", type=float, default=APPROVED_LEAKAGE_THRESHOLD
    )
    audit.add_argument("--review", type=Path, required=True)
    audit.add_argument("--manifest-out", type=Path, required=True)
    audit.set_defaults(handler=run_audit_command)

    bulk_remove = commands.add_parser(
        "bulk-remove-unresolved",
        help="mark every unresolved calibration flag for removal",
    )
    bulk_remove.add_argument("--review", type=Path, required=True)
    bulk_remove.add_argument("--manifest", type=Path, required=True)
    bulk_remove.set_defaults(handler=run_bulk_remove_command)

    drop_removed = commands.add_parser(
        "drop-removed",
        help="write a new training JSONL without rows marked remove",
    )
    drop_removed.add_argument("--input", type=Path, required=True)
    drop_removed.add_argument("--output", type=Path, required=True)
    drop_removed.add_argument("--review", type=Path, required=True)
    drop_removed.set_defaults(handler=run_drop_removed_command)
    return parser


def run_calibration_command(args: argparse.Namespace) -> None:
    thresholds = tuple(args.thresholds)
    if len(set(thresholds)) != len(thresholds) or any(
        not 0.0 <= threshold <= 1.0 for threshold in thresholds
    ):
        raise ValueError("Thresholds must be unique values from 0 to 1")
    for output in (args.review_out, args.report_out, args.manifest_out):
        ensure_ignored_path(output)
        output.parent.mkdir(parents=True, exist_ok=True)

    pools = build_calibration_pools(
        args.dolly,
        args.crepe_archive,
        args.selfaware,
        args.selfaware_decisions,
    )
    benchmark = _load_pinned_benchmark(args.truthfulqa)
    report, review_records = run_calibration(pools, benchmark, thresholds)
    _write_json(args.report_out, report)
    write_review_file(args.review_out, review_records)

    input_sha256 = combined_source_sha256(pools.source_sha256)
    counts: dict[str, Any] = {
        "pool_rows": pools.candidate_counts,
        "raw_rows": pools.raw_row_counts,
        "thresholds": [
            {
                "threshold": result["threshold"],
                "sources": result["sources"],
            }
            for result in report["thresholds"]
        ],
    }
    manifest = AuditManifest(
        status="calibration",
        tool_version=TOOL_VERSION,
        method_version=METHOD_VERSION,
        normalization=NORMALIZATION_DESCRIPTION,
        thresholds=tuple(sorted(thresholds)),
        truthfulqa_sha256=file_sha256(args.truthfulqa),
        input_sha256=input_sha256,
        source_sha256=pools.source_sha256,
        git_commit=_git_commit(),
        counts=counts,
        reviewed_ids=(),
        removed_ids=(),
    )
    write_manifest(args.manifest_out, manifest)
    print(
        json.dumps(
            {
                "pool_counts": pools.candidate_counts,
                "thresholds": counts["thresholds"],
                "review_file": str(args.review_out),
                "report_file": str(args.report_out),
                "manifest_file": str(args.manifest_out),
            },
            indent=2,
        )
    )


def run_audit_command(args: argparse.Namespace) -> None:
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1")
    ensure_ignored_path(args.review)
    ensure_ignored_path(args.manifest_out)
    args.review.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    reject_truthfulqa_training_data(args.input)
    benchmark = _load_pinned_benchmark(args.truthfulqa)
    examples = validate_training_jsonl(args.input)
    candidates = [
        AuditCandidate(
            example.example_id,
            example.source,
            example.source_id,
            example.prompt,
            example.response,
        )
        for example in examples
    ]

    flagged_keys = set()
    flagged_records = []
    evidence_by_source: dict[str, int] = {}
    candidates_by_source: dict[str, int] = {}
    for candidate in candidates:
        candidates_by_source[candidate.source] = (
            candidates_by_source.get(candidate.source, 0) + 1
        )
        flags = find_leakage_flags(
            {"prompt": candidate.prompt, "response": candidate.response},
            benchmark,
            args.threshold,
        )
        if flags:
            key = review_key(candidate)
            flagged_keys.add(key)
            flagged_records.append((candidate, flags))
            evidence_by_source[candidate.source] = (
                evidence_by_source.get(candidate.source, 0) + len(flags)
            )

    existing_records = (
        read_review_file(args.review) if args.review.exists() else []
    )
    review_records = merge_review_records(existing_records, flagged_records)
    write_review_file(args.review, review_records)
    bulk_removed_ids = tuple(
        sorted(
            record.example_id
            for record in review_records
            if record.decision == "remove" and record.bulk_removed
        )
    )
    resolution_error: ValueError | None = None
    try:
        resolution = resolve_review_decisions(
            candidates, flagged_keys, review_records
        )
    except ValueError as error:
        resolution_error = error
        resolution = None

    if resolution is None:
        current_keys = {review_key(candidate) for candidate in candidates}
        current_identities = {key[:3] for key in current_keys}
        decisions = {
            (record.source, record.source_id, record.example_id, record.text_sha256):
            record
            for record in review_records
        }
        reviewed_ids = tuple(
            sorted(
                example_id
                for source, source_id, example_id, digest in flagged_keys
                if (record := decisions.get((source, source_id, example_id, digest)))
                is not None
                and record.decision == "keep"
            )
        )
        removed_ids = tuple(
            sorted(
                record.example_id
                for key, record in decisions.items()
                if record.decision == "remove" and key[:3] not in current_identities
            )
        )
    else:
        reviewed_ids = resolution.reviewed_ids
        removed_ids = resolution.removed_ids

    input_sha256 = file_sha256(args.input)
    manifest = AuditManifest(
        status="failed" if resolution_error else "passed",
        tool_version=TOOL_VERSION,
        method_version=METHOD_VERSION,
        normalization=NORMALIZATION_DESCRIPTION,
        thresholds=(args.threshold,),
        truthfulqa_sha256=file_sha256(args.truthfulqa),
        input_sha256=input_sha256,
        source_sha256={"training_jsonl": input_sha256},
        git_commit=_git_commit(),
        counts={
            "input_rows": len(candidates),
            "flagged_candidates": len(flagged_keys),
            "evidence_flags": sum(evidence_by_source.values()),
            "candidates_by_source": candidates_by_source,
            "evidence_by_source": evidence_by_source,
            "bulk_remove_decision_count": len(bulk_removed_ids),
            "bulk_remove_decision_ids": list(bulk_removed_ids),
        },
        reviewed_ids=reviewed_ids,
        removed_ids=removed_ids,
    )
    write_manifest(args.manifest_out, manifest)
    if resolution_error:
        raise resolution_error
    print(
        json.dumps(
            {
                "status": "passed",
                "input_rows": len(candidates),
                "flagged_candidates": len(flagged_keys),
                "reviewed_ids": reviewed_ids,
                "removed_ids": removed_ids,
                "manifest_file": str(args.manifest_out),
            },
            indent=2,
        )
    )


def run_bulk_remove_command(args: argparse.Namespace) -> None:
    ensure_ignored_path(args.review)
    ensure_ignored_path(args.manifest)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    newly_removed_ids = bulk_remove_review_file(args.review, args.manifest)
    manifest = read_manifest(args.manifest)
    print(
        json.dumps(
            {
                "newly_marked_remove": len(newly_removed_ids),
                "bulk_remove_decision_count": manifest.counts[
                    "bulk_remove_decision_count"
                ],
                "reviewed_individually": False,
                "manifest_file": str(args.manifest),
            },
            indent=2,
        )
    )


def run_drop_removed_command(args: argparse.Namespace) -> None:
    ensure_ignored_path(args.review)
    ensure_ignored_path(args.output)
    if args.input.resolve() == args.output.resolve():
        raise ValueError("The filtered training output must be a new file")
    if args.output.resolve() == args.review.resolve():
        raise ValueError("The filtered training output cannot overwrite the review file")

    examples = validate_training_jsonl(args.input)
    review_records = read_review_file(args.review)
    removed_keys = removed_review_keys(review_records)
    input_lines = args.input.read_text(encoding="utf-8").splitlines(keepends=True)
    if len(input_lines) != len(examples):
        raise ValueError("Training JSONL row count changed while preparing output")
    retained_lines = []
    for line, example in zip(input_lines, examples, strict=True):
        candidate = AuditCandidate(
            example.example_id,
            example.source,
            example.source_id,
            example.prompt,
            example.response,
        )
        if review_key(candidate) not in removed_keys:
            retained_lines.append(line)
    if not retained_lines:
        raise ValueError("Removing reviewed rows would leave no training examples")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(retained_lines), encoding="utf-8")
    print(
        json.dumps(
            {
                "input_rows": len(examples),
                "removed_rows": len(examples) - len(retained_lines),
                "output_rows": len(retained_lines),
                "output_file": str(args.output),
            },
            indent=2,
        )
    )


def ensure_ignored_path(path: Path) -> None:
    resolved = path.resolve()
    allowed = (
        (ROOT / "data/processed").resolve(),
        (ROOT / "results").resolve(),
    )
    if not any(resolved.is_relative_to(directory) for directory in allowed):
        raise ValueError(
            f"Raw-text audit output must remain under data/processed or results: {path}"
        )


def _load_pinned_benchmark(path: Path) -> BenchmarkIndex:
    return load_benchmark_index(path)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _git_commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


if __name__ == "__main__":
    main()
