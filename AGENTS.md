# Project Agent Preferences (`job-hunter`)

## Terminal Command Output Format
- Always provide all required `zsh` / PowerShell commands together in **one single copy-pasteable batch** (one fenced code block), rather than splitting commands across multiple sections or snippets.
- **macOS `zsh` safety:** Do **not** put `#` comment lines inside copy-pasteable `zsh` batches (interactive macOS `zsh` disables `INTERACTIVE_COMMENTS` by default and fails with `zsh: parse error` on parentheses or special characters in comments). Keep command batches pure, directly executable commands (or omit comments completely).

## Engineering Workflow: Test-Driven Development (TDD)
- Work like a disciplined **Test-Driven Development (TDD)** software engineer on every new feature, refactor, or bug fix.
- **Tests first (test sketches before implementation):** Before implementing any new functionality, first write focused tests (test sketches specifying the expected contracts, edge cases, and failure modes) that fail initially and serve as the specification the production code will fulfill.
- Follow the **Red -> Green -> Refactor** cycle:
  1. **Red:** Add or update unit tests defining the intended behavior and verify they fail for the expected reason.
  2. **Green:** Write the minimal, clean production code required to make the tests pass.
  3. **Refactor:** Clean up structure, typing, and readability while keeping the full test suite green.
- Keep unit tests fast, deterministic, and offline (mock external APIs, Playwright browser objects, subprocesses, and HTTP calls) and maintain high code coverage (~90%+ across `src/` and `job-hunter.py`).
