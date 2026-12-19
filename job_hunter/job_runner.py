"""Run ``job-hunter.py`` without output and return the parsed run report (zero LLM calls)."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from typing import Any

from sdlc_rag_mcp.config import ProjectProfile
from sdlc_rag_mcp.run_report import parse_run_report


def run_job_hunter_process(
    profile: ProjectProfile,
    *,
    discover: bool = True,
    target_matches: int = 10,
    max_evaluations: int = 50,
    evaluate_only: bool = False,
    subprocess_run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Run ``job-hunter.py`` synchronously with suppressed stdout/stderr and return compact stats."""
    if int(target_matches) < 1:
        raise ValueError("target_matches must be >= 1.")
    if int(max_evaluations) < 1:
        raise ValueError("max_evaluations must be >= 1.")

    python_bin = profile.project_root / ".venv" / "bin" / "python"
    script_path = profile.project_root / "job-hunter.py"
    if not python_bin.is_file():
        raise FileNotFoundError(f"Project Python interpreter not found: {python_bin}")
    if not script_path.is_file():
        raise FileNotFoundError(f"job-hunter.py not found: {script_path}")

    cmd: list[str] = [str(python_bin), str(script_path)]
    if discover:
        cmd.append("--discover")
    cmd.extend(["--target-matches", str(int(target_matches)), "--max-evaluations", str(int(max_evaluations))])
    if evaluate_only:
        cmd.append("--evaluate-only")

    started = time.monotonic()
    completed = subprocess_run(
        cmd,
        cwd=str(profile.project_root),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        shell=False,
        check=False,
    )
    duration_seconds = round(time.monotonic() - started, 2)

    report: dict[str, Any]
    try:
        report = parse_run_report(profile.logs_dir, log_file="latest")
    except FileNotFoundError:
        report = {"log_file": None}

    return {
        "exit_code": int(getattr(completed, "returncode", 0)),
        "duration_seconds": duration_seconds,
        **report,
    }
