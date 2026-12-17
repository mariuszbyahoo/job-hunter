# Project Agent Preferences (`job-hunter`)

## Terminal Command Output Format
- Always provide all required `zsh` / PowerShell commands together in **one single copy-pasteable batch** (one fenced code block), rather than splitting commands across multiple sections or snippets.
- **macOS `zsh` safety:** Do **not** put `#` comment lines inside copy-pasteable `zsh` batches (interactive macOS `zsh` disables `INTERACTIVE_COMMENTS` by default and fails with `zsh: parse error` on parentheses or special characters in comments).

## Engineering Workflow: Test-Driven Development (TDD)
- Follow **Red -> Green -> Refactor**: write failing `unittest` cases first, implement minimal production code, then refactor.
- Prefer compact, table-driven `self.subTest(...)` unit tests covering the **4-case contract**:
  1. Happy path
  2. Boundary / edge case
  3. Invalid / empty input
  4. Security / guardrail behavior
- Keep unit tests fast, deterministic, and 100% offline (mock Gemini, Playwright, subprocesses, and HTTP calls).

## Token-Saving & Unified `sdlc-rag-mcp` Workflow
- Always query `sdlc-rag-mcp` (`search_project(project="job-hunter", query=..., top_k=3..6)`, `triage_logs(project="job-hunter")`) instead of scanning whole directories.
- Prefer minimal exact-match diffs rather than full-file rewrites.
- Use `run_autofix_cycle(project="job-hunter", dry_run=True)` first to preview fixes before running with `dry_run=False` on an isolated `autofix/*` branch.
- Start a fresh chat session after completing a commit to avoid paying for stale context.

## System Reference Maintenance Policy
- `docs/SYSTEM_REFERENCE.md` (gitignored, local-only) is the single source of truth documenting 100% of modules, classes, methods, functions, CLI flags, and configuration in `job-hunter`.
- **Mandatory sync rule:** Whenever ANY code, function signature, behavior, CLI flag, database schema, or configuration/environment variable in `job-hunter.py` or `src/` is added, modified, or removed, update `docs/SYSTEM_REFERENCE.md` in the same change.
- **Shared Docs Export Rule (Mandatory):** After completing any task and updating `AGENTS.md` or `docs/SYSTEM_REFERENCE.md` (or `SYSTEM_REFERENCE.md` at repo root if located there), automatically copy the updated file(s) into `~/dev/AI-dev/RootFolderDocs/` using the exact naming convention `"<project_name>|<FILENAME>.md"` (for example: `"job-hunter|AGENTS.md"`, `"job-hunter|SYSTEM_REFERENCE.md"`). Always create `~/dev/AI-dev/RootFolderDocs/` if it does not exist and always double-quote destination paths containing `|` in shell commands.
- **Safe Markdown Edit Guardrail:** Never run global find-and-replace on generic Markdown separators like `---` or `|`. Always anchor edits with unique surrounding context (heading or exact table row), verify that Markdown table separators (`|---|---|`) and horizontal rules (`---`) remain intact after editing, and double-check that updated tool/test counts and symbols stay consistent across sections.
