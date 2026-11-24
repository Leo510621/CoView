"""Exercise the byte integrity boundary using the same inventory as the single-rank worker."""

import json

import pytest

from coview_verl import campaign
from coview_verl.checkpoint_integrity import seal_checkpoint, inspect_checkpoint
from coview_verl.checkpoint_retention import REQUIRED_FILES


def folder(root, step):
    target = root / "checkpoints" / f"global_step_{step}"
    for name in REQUIRED_FILES:
        file = target / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(name.encode())
    return target


def receipt(root, path, **fields):
    row = {
        "event": "official_checkpoint_complete",
        "global_step": int(path.name.split("_")[-1]),
        "checkpoint": str(path),
        **fields,
    }
    with (root / "trainer-events.jsonl").open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    return row


def test_checksum_detects_equal_size_corruption_before_load(tmp_path):
    path = folder(tmp_path, 1)
    files, digest = seal_checkpoint(path)
    row = receipt(tmp_path, path, files=files, sha256sums=digest)
    assert inspect_checkpoint(path, row, verify_payloads=True) == "sha256_verified"
    payload = path / "data.pt"
    payload.write_bytes(b"x" * payload.stat().st_size)
    with pytest.raises(ValueError, match=r"SHA256 mismatch.*data.pt"):
        inspect_checkpoint(path, row, verify_payloads=True)


def test_missing_or_corrupt_manifest_is_not_treated_as_legacy(tmp_path):
    one, two = (folder(tmp_path, step) for step in (1, 2))
    old = receipt(tmp_path, one)
    assert inspect_checkpoint(one, old, verify_payloads=True) == "legacy_size_only"
    files, digest = seal_checkpoint(two)
    row = receipt(tmp_path, two, files=files, sha256sums=digest)
    checksum = two / "SHA256SUMS"
    checksum.write_bytes(checksum.read_bytes().replace(b"data.pt", b"else.pt"))
    with pytest.raises(ValueError, match="SHA256SUMS"):
        inspect_checkpoint(two, row, verify_payloads=True)
    checksum.unlink()
    with pytest.raises(ValueError, match="SHA256SUMS"):
        inspect_checkpoint(two, row, verify_payloads=True)
    assert campaign.latest_complete_checkpoint(tmp_path, 2) == (one, 1)
    with pytest.raises(ValueError, match="completion receipt"):
        inspect_checkpoint(two, None, verify_payloads=True)


def test_standalone_sealed_copy_rejects_omissions_and_path_traversal(tmp_path):
    path = folder(tmp_path, 0)
    seal_checkpoint(path)
    assert inspect_checkpoint(path, None, verify_payloads=True) == "sha256_verified"
    checksum = path / "SHA256SUMS"
    original = checksum.read_text()
    checksum.write_text(
        "".join(
            line for line in original.splitlines(keepends=True) if not line.endswith("  data.pt\n")
        )
    )
    with pytest.raises(ValueError, match="inventory"):
        inspect_checkpoint(path, None, verify_payloads=True)
    checksum.write_text(original.replace("  data.pt", "  ../data.pt"))
    with pytest.raises(ValueError):
        inspect_checkpoint(path, None, verify_payloads=True)


def test_interrupted_rewrite_invalidates_older_completion(tmp_path):
    path = folder(tmp_path, 1)
    receipt(tmp_path, path)
    receipt(tmp_path, path, event="official_checkpoint_save_started")
    with pytest.raises(RuntimeError, match="no complete checkpoint"):
        campaign.latest_complete_checkpoint(tmp_path, 1)


def test_failed_publication_leaves_plain_payloads_unverified(tmp_path, monkeypatch):
    from coview_verl import checkpoint_integrity

    path = folder(tmp_path, 0)

    def fail_replace(source, destination):
        raise OSError("read-only filesystem")

    monkeypatch.setattr(checkpoint_integrity.os, "replace", fail_replace)
    with pytest.raises(OSError, match="read-only filesystem"):
        seal_checkpoint(path)
    assert not (path / "SHA256SUMS").exists()
    assert not list(path.glob(".sha256-*"))
    with pytest.raises(ValueError, match="completion receipt"):
        inspect_checkpoint(path, None, verify_payloads=True)
