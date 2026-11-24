"""Publish SHA256SUMS after verl saves and verify it before tensor deserialization."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .provenance import sha256_file

RESTART_FILES = (
    "data.pt",
    "actor/model_world_size_1_rank_0.pt",
    "actor/optim_world_size_1_rank_0.pt",
    "actor/extra_state_world_size_1_rank_0.pt",
)
REQUIRED_FILES = (
    *RESTART_FILES,
    "actor/lora_adapter/adapter_model.safetensors",
    "actor/lora_adapter/adapter_config.json",
)
MANIFEST = "SHA256SUMS"
RETIREMENT_FILE = "checkpoint-retirement.json"


def checkpoint_payload(folder, relative, *, missing_ok=False):
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("checkpoint inventory contains an unsafe path")
    path = folder / relative
    if path.resolve() != path or any(
        p.is_symlink() for p in (path, *path.parents) if p != folder.parent
    ):
        raise ValueError("checkpoint payload must not traverse a symlink")
    if missing_ok and not path.exists():
        return path
    if not path.is_file() or path.stat().st_size <= 0:
        raise ValueError("checkpoint payload missing or empty: " + str(path))
    return path


def seal_checkpoint(folder):
    """Hash the finished payloads once and atomically publish the checksum inventory."""
    folder = Path(folder).resolve()
    files = sorted(
        p.relative_to(folder).as_posix()
        for p in folder.rglob("*")
        if p.is_file()
        and p != folder / MANIFEST
        and not (p.parent == folder and p.name.startswith(".sha256-"))
    )
    if not set(REQUIRED_FILES).issubset(files) or RETIREMENT_FILE in files:
        raise ValueError(f"incomplete or retired checkpoint: {folder}")
    lines = []
    for name in files:
        if any(c in name for c in "\r\n\\"):
            raise ValueError(f"unsupported checkpoint filename: {name!r}")
        lines.append(f"{sha256_file(checkpoint_payload(folder, name))}  {name}\n")
    content = "".join(lines).encode("utf-8")
    # A reservation in this directory also handles checkpoints on a separate mount.
    stage = NamedTemporaryFile(dir=folder, prefix=".sha256-", delete=False)
    try:
        with stage:
            stage.write(content)
            stage.flush()
            os.fsync(stage.fileno())
        os.replace(stage.name, folder / MANIFEST)
    finally:
        Path(stage.name).unlink(missing_ok=True)
    return files + [MANIFEST], hashlib.sha256(content).hexdigest()


def inspect_checkpoint(folder, receipt, *, verify_payloads):
    """Validate the inventory at selection; read payload bytes at the actual restore."""
    folder = Path(folder).resolve()
    manifest = folder / MANIFEST
    if (folder / RETIREMENT_FILE).exists():
        raise ValueError(f"checkpoint is retired: {folder}")
    if receipt is not None and receipt["event"] != "official_checkpoint_complete":
        raise ValueError(f"checkpoint has an unfinished save: {folder}")
    if not manifest.exists():
        if receipt is None:
            raise ValueError(
                f"checkpoint lacks both SHA256SUMS and a legacy completion receipt: {folder}"
            )
        if "sha256sums" in receipt or MANIFEST in receipt.get("files", []):
            raise ValueError(f"checkpoint missing its recorded SHA256SUMS: {folder}")
        for name in set(receipt.get("files", ())) | set(RESTART_FILES):
            checkpoint_payload(folder, name)
        return "legacy_size_only"

    content = checkpoint_payload(folder, MANIFEST).read_bytes()
    if (
        receipt is not None
        and "sha256sums" in receipt
        and hashlib.sha256(content).hexdigest() != receipt["sha256sums"]
    ):
        raise ValueError(f"SHA256SUMS differs from its completion receipt: {folder}")
    inventory = {}
    for line in content.decode("utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if (
            not separator
            or not re.fullmatch("[0-9a-f]{64}", digest)
            or name != Path(name).as_posix()
            or name in inventory
            or name == MANIFEST
        ):
            raise ValueError(f"invalid SHA256SUMS entry: {folder}")
        inventory[name] = digest
    if not set(REQUIRED_FILES).issubset(inventory) or (
        receipt is not None
        and "sha256sums" in receipt
        and set(receipt["files"]) != set(inventory) | {MANIFEST}
    ):
        raise ValueError(f"SHA256SUMS inventory does not cover the saved checkpoint: {folder}")
    for name, digest in inventory.items():
        file = checkpoint_payload(folder, name)
        if verify_payloads and sha256_file(file) != digest:
            raise ValueError(f"checkpoint SHA256 mismatch: {file}")
    return "sha256_verified" if verify_payloads else "manifest_checked"
