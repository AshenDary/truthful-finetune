import hashlib

import pytest

from truthful_ft.manifest import AuditManifest, read_manifest, write_manifest


def example_manifest() -> AuditManifest:
    return AuditManifest(
        status="passed",
        tool_version="0.1.0",
        method_version="truthfulqa-leakage-v1",
        normalization="NFKC and case-fold",
        thresholds=(0.6,),
        truthfulqa_sha256="a" * 64,
        input_sha256="b" * 64,
        source_sha256={"source": "c" * 64},
        git_commit="abc123",
        counts={"input_rows": 1, "flags": 1},
        reviewed_ids=("example-1",),
        removed_ids=(),
    )


def test_manifest_round_trips_without_candidate_text(tmp_path) -> None:
    path = tmp_path / "manifest.json"
    manifest = example_manifest()
    write_manifest(path, manifest)

    loaded = read_manifest(path)

    assert loaded == manifest
    content = path.read_text(encoding="utf-8")
    assert "raw candidate prompt" not in content
    assert "example-1" in content


def test_manifest_rejects_invalid_status_and_hash() -> None:
    invalid = example_manifest().to_mapping()
    invalid["status"] = "passed-ish"
    with pytest.raises(ValueError, match="status"):
        AuditManifest.from_mapping(invalid)

    invalid = example_manifest().to_mapping()
    invalid["input_sha256"] = hashlib.sha256(b"short").hexdigest()[:-1]
    with pytest.raises(ValueError, match="SHA-256"):
        AuditManifest.from_mapping(invalid)


def test_manifest_rejects_extra_fields() -> None:
    invalid = example_manifest().to_mapping()
    invalid["prompt"] = "raw candidate prompt"

    with pytest.raises(ValueError, match="fields mismatch"):
        AuditManifest.from_mapping(invalid)
