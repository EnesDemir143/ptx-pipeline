"""Locking of settings and write-once JSON records (protokol §13.1).

One convention, taken from stage 2: `<file>.sha256` holds the SHA-256 of `<file>`.
`lock_file`/`require_locked` guard the human-approved settings; `write_once_json`
writes a run record once and refuses to overwrite a different one, so a rerun can
never silently replace a completed CV/FD artefact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional, Union

from sharpness_matters.ptx.corrected.frozen import sha256_file

_HASH_SUFFIX = ".sha256"


class LockError(RuntimeError):
    """A settings file is unlocked, changed after locking, or a record conflicts."""


def _hash_path(path: Path) -> Path:
    return Path(str(path) + _HASH_SUFFIX)


def _recorded_digest(hash_file: Path) -> Optional[str]:
    if not hash_file.is_file():
        return None
    return hash_file.read_text(encoding="utf-8").split()[0]


def lock_file(path: Union[str, Path]) -> str:
    """Write `<path>.sha256`; idempotent when equal, `LockError` when different."""
    path = Path(path)
    if not path.is_file():
        raise LockError(f"{path}: cannot lock a missing file")
    digest = sha256_file(path)
    hash_file = _hash_path(path)
    recorded = _recorded_digest(hash_file)
    if recorded is None:
        hash_file.write_text(digest + "\n", encoding="utf-8")
    elif recorded != digest:
        raise LockError(
            f"{path}: locked hash {recorded} does not match the file ({digest}); "
            "the settings changed after they were locked"
        )
    return digest


def require_locked(path: Union[str, Path]) -> str:
    """Return the locked digest; `LockError` when unlocked or changed since."""
    path = Path(path)
    if not path.is_file():
        raise LockError(f"{path}: settings file does not exist")
    hash_file = _hash_path(path)
    recorded = _recorded_digest(hash_file)
    if recorded is None:
        raise LockError(
            f"{path}: not locked ({hash_file.name} is missing); approve the settings "
            "and run the matching `ptx3 lock` command first"
        )
    digest = sha256_file(path)
    if recorded != digest:
        raise LockError(
            f"{path}: hash mismatch (locked {recorded}, file {digest}); the settings "
            "changed after they were locked"
        )
    return digest


def write_once_json(path: Union[str, Path], obj: Any) -> str:
    """Write `obj` as canonical JSON once and lock it; different content raises.

    Same content is a no-op (the hash file is completed if it is missing). Returns
    the SHA-256 of the written file.
    """
    path = Path(path)
    payload = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    hash_file = _hash_path(path)
    if path.is_file():
        existing = path.read_text(encoding="utf-8")
        if existing != payload:
            raise LockError(
                f"{path}: already written with different content; run records are "
                "write-once (delete nothing, rerun under a new run id)"
            )
        digest = sha256_file(path)
        recorded = _recorded_digest(hash_file)
        if recorded is None:
            hash_file.write_text(digest + "\n", encoding="utf-8")
        elif recorded != digest:
            raise LockError(
                f"{path}: hash mismatch (recorded {recorded}, file {digest})"
            )
        return digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    digest = sha256_file(path)
    hash_file.write_text(digest + "\n", encoding="utf-8")
    return digest
