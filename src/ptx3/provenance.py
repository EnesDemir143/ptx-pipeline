"""Run provenance: the environment and the two git checkouts a record cites.

Every run record (`run_meta.json`, `fd_record.json`, the E1 exposure log) must say
which code produced it and whether that code was dirty (protokol §7.1, §13.1). The
pipeline is not the only moving part: candidate training imports stage 2, so both
commits are recorded and the stage-2 checkout is located from the installed package
rather than hard-coded.

`git_commit` fails closed on the dirty flag: a path outside a git work tree, a work
tree without a commit or a failing `git` binary returns ``dirty=True`` because
cleanliness cannot then be proven.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple


def pipeline_root() -> Path:
    """Absolute path of `kod/bizim_kod/ptx-pipeline` (the package's project root)."""
    return Path(__file__).resolve().parents[2]


def stage2_root() -> Path:
    """Absolute path of the editable stage-2 checkout (`sharpness_matters` package)."""
    import sharpness_matters

    return Path(sharpness_matters.__file__).resolve().parents[1]


def _git(path: Path, *args: str) -> Optional[str]:
    """Run `git -C <path> ...`; return stripped stdout or None when it fails."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(path)] + list(args),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except OSError:
        return None
    if completed.returncode != 0:
        return None
    return completed.stdout.decode("utf-8", errors="replace").strip()


def git_commit(path: Any) -> Tuple[Optional[str], bool]:
    """Return ``(HEAD sha, dirty)`` for the work tree that contains ``path``.

    ``dirty`` is True when `git status --porcelain` reports anything inside ``path``
    (or anywhere in the work tree when ``path`` *is* the work tree), and also when the
    state cannot be established at all: an unverifiable checkout is never "clean".
    """
    target = Path(path).resolve()
    top_level = _git(target, "rev-parse", "--show-toplevel")
    if not top_level:
        return None, True
    root = Path(top_level)
    sha = _git(root, "rev-parse", "HEAD") or None
    if sha is None:
        return None, True
    relative = "."
    if target != root:
        try:
            relative = str(target.relative_to(root))
        except ValueError:
            relative = "."
    status = _git(root, "status", "--porcelain", "--", relative)
    if status is None:
        return sha, True
    return sha, bool(status)


def _cpu_model() -> Optional[str]:
    """The CPU model name from `/proc/cpuinfo`, else `platform.processor()`/None."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                key, separator, value = line.partition(":")
                if separator and key.strip().lower() == "model name":
                    name = value.strip()
                    if name:
                        return name
    except OSError:
        pass
    import platform

    name = platform.processor()
    return name.strip() if name and name.strip() else None


def _gpu_name(torch: Any) -> Optional[str]:
    """Name of device 0 when CUDA is usable; `None` otherwise (CPU-only runs)."""
    try:
        if torch.cuda.is_available():
            return str(torch.cuda.get_device_name(0))
    except (AssertionError, RuntimeError):
        pass
    return None


def environment(device: Optional[str] = None) -> Dict[str, Any]:
    """Versions, device and hardware of the interpreter that produced a record."""
    import platform

    import pytorch_lightning
    import timm
    import torch

    resolved = device
    if resolved is None:
        resolved = "cuda" if torch.cuda.is_available() else "cpu"
    cudnn = torch.backends.cudnn.version()
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "timm": str(timm.__version__),
        "lightning": str(pytorch_lightning.__version__),
        "device": str(resolved),
        "gpu_name": _gpu_name(torch),
        "cuda_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cudnn_version": str(cudnn) if cudnn is not None else None,
        "cpu_model": _cpu_model(),
    }


def commit_fields(path: Any, prefix: str) -> Dict[str, Any]:
    """``{prefix_commit, prefix_dirty}`` for one checkout (record helper)."""
    sha, dirty = git_commit(path)
    return {prefix + "_commit": sha, prefix + "_dirty": bool(dirty)}
