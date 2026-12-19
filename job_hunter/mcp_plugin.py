"""Job Hunter tools for the ``sdlc-rag-mcp`` server.

Enable with ``SDLC_RAG_PLUGINS=job_hunter.mcp_plugin`` in the server's ``.env``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from job_hunter.job_runner import run_job_hunter_process
from job_hunter.open_tab import learn_from_open_tab as learn_tab_playbook
from job_hunter.tab_recorder import TabActionRecorder
from sdlc_rag_mcp.config import ProjectProfile, load_project_profile, resolve_project_profile
from sdlc_rag_mcp.domain_playbook import DEFAULT_PLAYBOOK_PATH

DEFAULT_PROJECT = "job-hunter"
PROFILES_DIR = Path(__file__).resolve().parent.parent / "profiles"


def _load_profile(project: str) -> ProjectProfile:
    if project.strip() in ("", DEFAULT_PROJECT):
        return load_project_profile(PROFILES_DIR, DEFAULT_PROJECT)
    return resolve_project_profile(project)


def _playbook_path(project: str) -> Path:
    return _load_profile(project).project_root / DEFAULT_PLAYBOOK_PATH


def register(mcp: Any) -> None:
    """Register the job-hunter run tool and the Chrome/CDP playbook tools."""
    recorder = TabActionRecorder()

    @mcp.tool()
    def run_job_hunter(
        project: str = DEFAULT_PROJECT,
        discover: bool = True,
        target_matches: int = 10,
        max_evaluations: int = 50,
        evaluate_only: bool = False,
    ) -> str:
        """Run job-hunter synchronously with suppressed output and return a compact JSON report."""
        result = run_job_hunter_process(
            _load_profile(project),
            discover=discover,
            target_matches=target_matches,
            max_evaluations=max_evaluations,
            evaluate_only=evaluate_only,
        )
        return json.dumps(result, indent=2)

    @mcp.tool()
    def learn_from_open_tab(
        cdp_url: str = "http://127.0.0.1:9222",
        domain: str = "",
        project: str = DEFAULT_PROJECT,
    ) -> str:
        """Inspect an open CDP Chrome tab's structure and record non-sensitive domain hints."""
        result = learn_tab_playbook(
            cdp_url=cdp_url,
            domain=domain,
            playbook_path=_playbook_path(project),
        )
        return json.dumps(result, indent=2)

    @mcp.tool()
    def start_recording_flow(
        cdp_url: str = "http://127.0.0.1:9222",
        domain: str = "",
        project: str = DEFAULT_PROJECT,
    ) -> str:
        """Attach to open CDP Chrome tabs and start recording structural user actions."""
        result = recorder.start_recording_flow(
            cdp_url=cdp_url,
            domain=domain,
            playbook_path=_playbook_path(project),
        )
        return json.dumps(result, indent=2)

    @mcp.tool()
    def stop_recording_flow(
        save: bool = True,
        project: str = DEFAULT_PROJECT,
    ) -> str:
        """Stop CDP action recording without closing Chrome and save distilled playbook steps."""
        result = recorder.stop_recording_flow(save=save, playbook_path=_playbook_path(project))
        return json.dumps(result, indent=2)
