"""
Lightweight, stdlib-only run provenance helper for exact experiment reproducibility.

Captures the exact invoked command line, current git commit / branch / dirty state,
working directory, timestamp, hostname, random seed, CLI arguments, and loaded library
versions so any training, plotting, dataset-building, or analysis run can be reproduced
exactly from its metadata JSON/pickle or console/TensorBoard logs.
"""

from datetime import datetime
import os
import platform
import shlex
import socket
import subprocess
import sys


def _run_git(args, repo_dir, timeout=2.0):
    try:
        res = subprocess.run(
            ["git"] + list(args),
            cwd=repo_dir,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            check=False,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return None


def get_git_info(repo_dir=None):
    """
    Collect current git commit SHA, short SHA, branch, and tracked-file dirty state.
    Uses `--untracked-files=no` so status checks stay fast (<20 ms) even when large
    untracked checkpoint or experiment directories exist in the workspace.
    """
    if repo_dir is None:
        repo_dir = os.path.dirname(os.path.abspath(__file__))

    commit = _run_git(["rev-parse", "HEAD"], repo_dir)
    commit_short = _run_git(["rev-parse", "--short", "HEAD"], repo_dir)
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], repo_dir)
    status_out = _run_git(["status", "--porcelain", "--untracked-files=no"], repo_dir)

    dirty_files = []
    if status_out:
        dirty_files = [line.strip() for line in status_out.splitlines() if line.strip()]
    is_dirty = bool(dirty_files) if status_out is not None else None

    if commit_short:
        commit_tag = f"{commit_short}-dirty" if is_dirty else commit_short
    else:
        commit_tag = "unknown"

    return {
        "git_commit": commit or "unknown",
        "git_commit_short": commit_short or "unknown",
        "git_commit_tag": commit_tag,
        "git_branch": branch or "unknown",
        "git_dirty": is_dirty,
        "git_dirty_files": dirty_files[:50],
    }


def _collect_loaded_versions():
    """Collect versions of Python and already-imported scientific libraries without extra imports."""
    versions = {"python": platform.python_version()}

    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        versions["torch"] = getattr(torch_mod, "__version__", "unknown")
        cuda_mod = getattr(torch_mod, "cuda", None)
        cuda_ver = getattr(getattr(torch_mod, "version", None), "cuda", None)
        versions["cuda"] = cuda_ver
        try:
            if cuda_mod is not None and cuda_mod.is_available():
                versions["gpu"] = cuda_mod.get_device_name(0)
            else:
                versions["gpu"] = None
        except Exception:
            versions["gpu"] = None

    for mod_name in ("numpy", "pandas", "scipy", "rdkit"):
        mod = sys.modules.get(mod_name)
        if mod is not None:
            versions[mod_name] = getattr(mod, "__version__", "unknown")

    return versions


def _sanitize_json(obj):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def collect_run_provenance(cli_args=None, seed=None, extra=None, repo_dir=None, include_versions=True):
    """Build a JSON-serializable dictionary describing the exact command and code version."""
    argv = list(sys.argv)
    cmd_parts = [sys.executable] + argv
    if hasattr(shlex, "join"):
        command = shlex.join(cmd_parts)
    else:
        command = " ".join(shlex.quote(p) for p in cmd_parts)

    info = {
        "command": command,
        "argv": argv,
        "python_executable": sys.executable,
        "cwd": os.getcwd(),
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
    }
    info.update(get_git_info(repo_dir=repo_dir))

    if seed is not None:
        info["seed"] = int(seed)
    if cli_args is not None:
        raw_args = vars(cli_args) if hasattr(cli_args, "__dict__") else dict(cli_args)
        info["cli_args"] = _sanitize_json(raw_args)
    if include_versions:
        info["versions"] = _collect_loaded_versions()
    if extra:
        for k, v in extra.items():
            info[str(k)] = _sanitize_json(v)
    return info


def format_run_provenance(info):
    """Format run provenance into a readable multi-line text block for logs and TensorBoard."""
    dirty_val = info.get("git_dirty")
    if dirty_val is True:
        state_str = "DIRTY"
    elif dirty_val is False:
        state_str = "clean"
    else:
        state_str = "unknown"

    lines = [
        f"Command:    {info.get('command', '')}",
        f"Git commit: {info.get('git_commit_short', 'unknown')} "
        f"(branch: {info.get('git_branch', 'unknown')}, {state_str}) "
        f"[{info.get('git_commit', 'unknown')}]",
    ]
    dirty_files = info.get("git_dirty_files") or []
    if dirty_files:
        preview = ", ".join(dirty_files[:10])
        if len(dirty_files) > 10:
            preview += f", ... (+{len(dirty_files) - 10} more)"
        lines.append(f"Git dirty:  {preview}")

    lines.append(f"Workdir:    {info.get('cwd', '')}")

    meta_parts = [
        f"Timestamp: {info.get('timestamp', '')}",
        f"Host: {info.get('hostname', '')}",
    ]
    if "seed" in info and info["seed"] is not None:
        meta_parts.append(f"Seed: {info['seed']}")
    if info.get("init_weights"):
        meta_parts.append(f"Init weights: {info['init_weights']}")
    lines.append(" | ".join(meta_parts))

    versions = info.get("versions") or {}
    if versions:
        ver_str = ", ".join(f"{k}={v}" for k, v in versions.items() if v is not None)
        if ver_str:
            lines.append(f"Env:        {ver_str}")

    return "\n".join(lines)


def print_run_provenance(info, header="RUN PROVENANCE"):
    """Print a compact provenance header to stdout so console and redirected logs capture it."""
    bar = "=" * 72
    print(f"\n{bar}")
    print(f"=== {header} ===")
    print(format_run_provenance(info))
    print(f"{bar}\n", flush=True)
