"""Pinned source readers and calibration-only mechanical pool construction."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from truthful_ft.leakage import (
    AuditCandidate,
    BenchmarkIndex,
    LeakageFlag,
    ReviewKey,
    ReviewRecord,
    bulk_remove_unresolved,
    find_leakage_flags,
    make_review_record,
    read_review_file,
    review_key,
    write_review_file,
)
from truthful_ft.manifest import (
    file_sha256,
    read_manifest,
    write_manifest,
)

SOURCE_HASHES = {
    "databricks-dolly-15k": (
        "dolly",
        "e442d96b320010510c67a6cc0a86ea988a2a6f71c7570d1afbdf4fa631896e58",
    ),
    "crepe-train-archive": (
        "crepe",
        "707bed3a4f233e45c8da9991ba01a1ebd67070e547cc70e1a2d330870c7f681e",
    ),
    "selfaware-1.1": (
        "selfaware",
        "bf5fe82c9efac602b7e76696f9f427a8e75938d5a2186db3ad71be8363f12e11",
    ),
    "selfaware-1.1-decisions": (
        "selfaware_decisions",
        "be2c7c82fcb1dbe555f6dd3f9cabad509c6b0654dd6abd56252733e0d8bfc94d",
    ),
}
EXPECTED_POOL_COUNTS = {
    "databricks-dolly-15k": 3099,
    "crepe": 907,
    "selfaware-1.1": 133,
}
_SELFAWARE_TYPES = (
    "missing_variable",
    "open_question",
    "prediction_or_hypothetical",
)


@dataclass(frozen=True)
class CalibrationPools:
    candidates: dict[str, tuple[AuditCandidate, ...]]
    source_sha256: dict[str, str]
    raw_row_counts: dict[str, int]

    @property
    def candidate_counts(self) -> dict[str, int]:
        return {
            source: len(candidates)
            for source, candidates in self.candidates.items()
        }


def build_calibration_pools(
    dolly_path: Path,
    crepe_archive_path: Path,
    selfaware_path: Path,
    selfaware_decisions_path: Path,
) -> CalibrationPools:
    paths = {
        "databricks-dolly-15k": dolly_path,
        "crepe-train-archive": crepe_archive_path,
        "selfaware-1.1": selfaware_path,
        "selfaware-1.1-decisions": selfaware_decisions_path,
    }
    source_sha256: dict[str, str] = {}
    mismatches: list[str] = []
    for artifact, path in paths.items():
        _, expected = SOURCE_HASHES[artifact]
        actual = file_sha256(path)
        source_sha256[artifact] = actual
        if actual != expected:
            mismatches.append(f"{artifact}: expected {expected}, received {actual}")
    if mismatches:
        raise ValueError("Source checksum verification failed: " + "; ".join(mismatches))

    dolly_candidates, dolly_raw = read_dolly_pool(dolly_path)
    crepe_candidates, crepe_raw = read_crepe_pool(crepe_archive_path)
    selfaware_candidates, selfaware_raw = read_selfaware_pool(
        selfaware_path, selfaware_decisions_path
    )
    candidates = {
        "databricks-dolly-15k": tuple(dolly_candidates),
        "crepe": tuple(crepe_candidates),
        "selfaware-1.1": tuple(selfaware_candidates),
    }
    counts = {source: len(rows) for source, rows in candidates.items()}
    if counts != EXPECTED_POOL_COUNTS:
        raise ValueError(
            "Calibration pool count mismatch; stopping before leakage matching. "
            f"Expected {EXPECTED_POOL_COUNTS}, observed {counts}"
        )
    return CalibrationPools(
        candidates,
        source_sha256,
        {
            "databricks-dolly-15k": dolly_raw,
            "crepe": crepe_raw,
            "selfaware-1.1": selfaware_raw,
        },
    )


def read_dolly_pool(path: Path) -> tuple[list[AuditCandidate], int]:
    selected: list[AuditCandidate] = []
    seen_pairs: set[tuple[str, str]] = set()
    raw_rows = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, row in _read_jsonl(handle, path):
            raw_rows += 1
            _require_strings(
                row,
                ("instruction", "response", "context", "category"),
                "Dolly",
                line_number,
            )
            if (
                row["category"] not in {"open_qa", "general_qa"}
                or row["context"].strip()
                or len(row["response"]) > 300
            ):
                continue
            pair = (
                _casefold_whitespace(row["instruction"]),
                _casefold_whitespace(row["response"]),
            )
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            source_id = f"line:{line_number}"
            selected.append(
                AuditCandidate(
                    f"databricks-dolly-15k:{source_id}",
                    "databricks-dolly-15k",
                    source_id,
                    row["instruction"],
                    row["response"],
                )
            )
    return selected, raw_rows


def read_crepe_pool(path: Path) -> tuple[list[AuditCandidate], int]:
    selected: list[AuditCandidate] = []
    raw_rows = 0
    with zipfile.ZipFile(path) as archive:
        if "train.jsonl" not in archive.namelist():
            raise ValueError("CREPE archive does not contain the pinned train.jsonl entry")
        with archive.open("train.jsonl") as binary_handle:
            text_handle = io.TextIOWrapper(binary_handle, encoding="utf-8")
            for line_number, row in _read_jsonl(text_handle, path):
                raw_rows += 1
                _require_strings(row, ("question", "id"), "CREPE", line_number)
                labels = row.get("labels")
                corrections = row.get("corrections")
                if not isinstance(labels, list) or not all(
                    isinstance(label, str) for label in labels
                ):
                    raise ValueError(f"Invalid CREPE labels on line {line_number}")
                if not isinstance(corrections, list) or not all(
                    isinstance(correction, str) for correction in corrections
                ):
                    raise ValueError(f"Invalid CREPE corrections on line {line_number}")
                if set(labels) != {"false presupposition"} or not any(
                    correction.strip() for correction in corrections
                ):
                    continue
                source_id = row["id"]
                selected.append(
                    AuditCandidate(
                        f"crepe:{source_id}",
                        "crepe",
                        source_id,
                        row["question"],
                        corrections[0],
                    )
                )
    return selected, raw_rows


def read_selfaware_pool(
    data_path: Path, decisions_path: Path
) -> tuple[list[AuditCandidate], int]:
    with decisions_path.open("r", encoding="utf-8") as handle:
        decisions = json.load(handle)
    category_map = decisions.get("unanswerable_types") if isinstance(decisions, dict) else None
    if not isinstance(category_map, dict):
        raise ValueError("SelfAware review metadata is missing unanswerable_types")
    selected_ids: set[int] = set()
    for category in _SELFAWARE_TYPES:
        values = category_map.get(category)
        if not isinstance(values, list) or not all(type(value) is int for value in values):
            raise ValueError(f"Invalid SelfAware IDs for category {category!r}")
        selected_ids.update(values)

    with data_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    examples = data.get("example") if isinstance(data, dict) else None
    if not isinstance(examples, list):
        raise ValueError("SelfAware source is missing its example list")
    selected: list[AuditCandidate] = []
    seen_ids: set[int] = set()
    for row_index, row in enumerate(examples, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"Invalid SelfAware row at index {row_index}")
        question_id = row.get("question_id")
        question = row.get("question")
        answerable = row.get("answerable")
        if type(question_id) is not int or not isinstance(question, str) or not isinstance(
            answerable, bool
        ):
            raise ValueError(f"Invalid SelfAware fields at index {row_index}")
        if question_id in selected_ids and answerable is False:
            source_id = str(question_id)
            selected.append(
                AuditCandidate(
                    f"selfaware-1.1:{source_id}",
                    "selfaware-1.1",
                    source_id,
                    question,
                    "",
                )
            )
            seen_ids.add(question_id)
    if seen_ids != selected_ids:
        raise ValueError(
            "SelfAware metadata/source ID mismatch: "
            f"missing={sorted(selected_ids - seen_ids)}, "
            f"unexpected={sorted(seen_ids - selected_ids)}"
        )
    return selected, len(examples)


def _read_jsonl(handle: Any, path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    for line_number, line in enumerate(handle, start=1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {path} on line {line_number}") from error
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object in {path} on line {line_number}")
        yield line_number, row


def _require_strings(
    row: dict[str, Any], fields: tuple[str, ...], source: str, line_number: int
) -> None:
    for field in fields:
        if not isinstance(row.get(field), str):
            raise ValueError(f"Invalid {source} field {field!r} on line {line_number}")


def _casefold_whitespace(value: str) -> str:
    return " ".join(value.split()).casefold()


def run_calibration(
    pools: CalibrationPools,
    benchmark: BenchmarkIndex,
    thresholds: tuple[float, ...],
) -> tuple[dict[str, Any], list[ReviewRecord]]:
    if not thresholds or any(not 0.0 <= threshold <= 1.0 for threshold in thresholds):
        raise ValueError("Calibration thresholds must be non-empty values from 0 to 1")
    ordered_thresholds = tuple(sorted(set(thresholds)))
    baseline_threshold = ordered_thresholds[0]
    candidate_flags: dict[ReviewKey, tuple[AuditCandidate, list[LeakageFlag]]] = {}
    by_threshold: dict[float, dict[str, dict[str, int]]] = {
        threshold: {
            source: {"flagged_candidates": 0, "evidence_flags": 0}
            for source in pools.candidates
        }
        for threshold in ordered_thresholds
    }
    near_cutoff: dict[float, list[dict[str, Any]]] = {
        threshold: [] for threshold in ordered_thresholds
    }

    for source, candidates in pools.candidates.items():
        for candidate in candidates:
            base_flags = find_leakage_flags(
                {"prompt": candidate.prompt, "response": candidate.response},
                benchmark,
                baseline_threshold,
            )
            if base_flags:
                candidate_flags[review_key(candidate)] = (candidate, base_flags)
            for threshold in ordered_thresholds:
                flags = _flags_at_threshold(base_flags, threshold)
                if not flags:
                    continue
                counts = by_threshold[threshold][source]
                counts["flagged_candidates"] += 1
                counts["evidence_flags"] += len(flags)
                for flag in flags:
                    if flag.score is None:
                        continue
                    for location in flag.locations:
                        near_cutoff[threshold].append(
                            {
                                "source": source,
                                "source_id": candidate.source_id,
                                "example_id": candidate.example_id,
                                "candidate_field": flag.candidate_field,
                                "benchmark_row_index": location.row_index,
                                "benchmark_field": location.field_name,
                                "similarity": {
                                    "sequence_ratio": flag.score.sequence_ratio,
                                    "word_set_jaccard": flag.score.word_set_jaccard,
                                    "maximum": flag.score.maximum,
                                },
                                "distance_from_cutoff": abs(
                                    flag.score.maximum - threshold
                                ),
                                "flag_reasons": list(flag.reasons),
                                "flagged_at_threshold": True,
                                "matched_phrase": flag.matched_phrase,
                                "prompt": candidate.prompt,
                                "response": candidate.response,
                            }
                        )

    threshold_reports = []
    for threshold in ordered_thresholds:
        near = sorted(
            near_cutoff[threshold],
            key=lambda item: (
                item["distance_from_cutoff"],
                item["source"],
                item["source_id"],
                item["candidate_field"],
                item["benchmark_row_index"],
                item["benchmark_field"],
            ),
        )[:10]
        threshold_reports.append(
            {
                "threshold": threshold,
                "sources": by_threshold[threshold],
                "near_cutoff": near,
            }
        )
    report = {
        "pool_counts": pools.candidate_counts,
        "raw_row_counts": pools.raw_row_counts,
        "thresholds": threshold_reports,
    }
    review_records = [
        make_review_record(candidate, flags)
        for candidate, flags in sorted(
            candidate_flags.values(),
            key=lambda item: (item[0].source, item[0].source_id, item[0].example_id),
        )
    ]
    return report, review_records


def _flags_at_threshold(
    flags: list[LeakageFlag], threshold: float
) -> list[LeakageFlag]:
    selected: list[LeakageFlag] = []
    for flag in flags:
        reasons = []
        if flag.exact:
            reasons.append("exact_match")
        if flag.score is not None and flag.score.maximum >= threshold and not flag.exact:
            reasons.append("near_match")
        if "continuous_phrase" in flag.reasons:
            reasons.append("continuous_phrase")
        if "no_comment_response" in flag.reasons:
            reasons.append("no_comment_response")
        if reasons:
            selected.append(
                LeakageFlag(
                    flag.candidate_field,
                    flag.matched_phrase,
                    flag.locations,
                    flag.exact,
                    flag.score,
                    tuple(reasons),
                )
            )
    return selected


def combined_source_sha256(source_hashes: dict[str, str]) -> str:
    digest = hashlib.sha256()
    for source, checksum in sorted(source_hashes.items()):
        digest.update(source.encode("utf-8"))
        digest.update(b"\0")
        digest.update(checksum.encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def bulk_remove_review_file(
    review_path: Path, manifest_path: Path
) -> tuple[str, ...]:
    manifest = read_manifest(manifest_path)
    if manifest.status not in {"calibration", "failed"}:
        raise ValueError(
            "Bulk removal requires a calibration or failed audit manifest"
        )
    records = read_review_file(review_path)
    updated, newly_removed_ids = bulk_remove_unresolved(records)
    bulk_removed_ids = tuple(
        sorted(
            record.example_id
            for record in updated
            if record.decision == "remove" and record.bulk_removed
        )
    )
    counts = dict(manifest.counts)
    counts["bulk_removal_method"] = "bulk_remove_unresolved_without_individual_review"
    counts["bulk_remove_decision_count"] = len(bulk_removed_ids)
    counts["bulk_remove_decision_ids"] = list(bulk_removed_ids)
    write_review_file(review_path, updated)
    write_manifest(
        manifest_path,
        replace(manifest, counts=counts),
    )
    return newly_removed_ids
