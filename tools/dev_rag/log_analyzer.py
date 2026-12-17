"""Deterministic runtime log analyzer for diagnosing job-hunter runs without LLM calls."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

_URL_IN_PARENS_RE = re.compile(r"\((https?://[^)\s]+)\)")
_NEEDS_VERIFICATION_RE = re.compile(r"Needs verification\b", re.IGNORECASE)
_CLOUDFLARE_RE = re.compile(r"Cloudflare/bot challenge detected\b", re.IGNORECASE)
_PREFILTER_RE = re.compile(r"Pre-filtered\s+'[^']*'\s*\([^)]*\):\s*(.+)$")
_EVALUATED_DECISION_RE = re.compile(r"\bEvaluated\b.*?\bdecision=(pass|reject)\b")
_RUN_SUMMARY_RE = re.compile(
    r"Run summary:.*?\bqualified=(\d+)\b.*?\brejected=(\d+)\b"
    r"(?:.*?\bneeds_verification=(\d+)\b)?"
)
_RATE_LIMIT_429_RE = re.compile(r"\b429\b|RESOURCE_EXHAUSTED")
_UNAVAILABLE_503_RE = re.compile(r"\b503\b|\bUNAVAILABLE\b")


@dataclass(frozen=True)
class LogIssuesSummary:
    """Aggregated operational diagnostics parsed from recent job-hunter log files."""

    files_analyzed: tuple[str, ...]
    dead_domains: tuple[tuple[str, int], ...]
    cloudflare_domains: tuple[tuple[str, int], ...]
    rate_limit_429_count: int
    unavailable_503_count: int
    prefilter_reasons: tuple[tuple[str, int], ...]
    qualified_total: int
    rejected_total: int
    needs_verification_total: int


def _extract_domain(line: str) -> str:
    match = _URL_IN_PARENS_RE.search(line)
    if not match:
        return ""
    host = (urlparse(match.group(1)).hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    return host


def summarize_log_issues(logs_dir: Path, *, limit_files: int = 5) -> LogIssuesSummary:
    """Parse the newest ``limit_files`` log files in ``logs_dir`` and aggregate key issues."""
    if limit_files <= 0 or not logs_dir.is_dir():
        return LogIssuesSummary(
            files_analyzed=(),
            dead_domains=(),
            cloudflare_domains=(),
            rate_limit_429_count=0,
            unavailable_503_count=0,
            prefilter_reasons=(),
            qualified_total=0,
            rejected_total=0,
            needs_verification_total=0,
        )

    # Sort newest first by filename timestamp (job-hunter-YYYYMMDD-HHMMSS.log) and mtime.
    log_files = sorted(
        logs_dir.glob("*.log"),
        key=lambda p: (p.name, p.stat().st_mtime),
        reverse=True,
    )[:limit_files]

    dead_domains: Counter[str] = Counter()
    cloudflare_domains: Counter[str] = Counter()
    prefilter_reasons: Counter[str] = Counter()
    rate_limit_429 = 0
    unavailable_503 = 0
    qualified_total = 0
    rejected_total = 0
    needs_verification_total = 0
    analyzed_names: list[str] = []

    for log_path in log_files:
        analyzed_names.append(log_path.name)
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue

        file_has_summary = False
        file_pass = 0
        file_reject = 0
        file_needs_verification = 0

        for line in lines:
            if _NEEDS_VERIFICATION_RE.search(line):
                file_needs_verification += 1
                domain = _extract_domain(line)
                if domain:
                    dead_domains[domain] += 1

            if _CLOUDFLARE_RE.search(line):
                domain = _extract_domain(line)
                if domain:
                    cloudflare_domains[domain] += 1

            if _RATE_LIMIT_429_RE.search(line):
                rate_limit_429 += 1

            if _UNAVAILABLE_503_RE.search(line):
                unavailable_503 += 1

            pf_match = _PREFILTER_RE.search(line)
            if pf_match:
                reason = pf_match.group(1).strip()
                if reason:
                    prefilter_reasons[reason] += 1

            eval_match = _EVALUATED_DECISION_RE.search(line)
            if eval_match:
                if eval_match.group(1) == "pass":
                    file_pass += 1
                else:
                    file_reject += 1

            summary_match = _RUN_SUMMARY_RE.search(line)
            if summary_match:
                file_has_summary = True
                qualified_total += int(summary_match.group(1))
                rejected_total += int(summary_match.group(2))
                if summary_match.group(3) is not None:
                    needs_verification_total += int(summary_match.group(3))
                else:
                    needs_verification_total += file_needs_verification

        if not file_has_summary:
            qualified_total += max(0, file_pass - file_needs_verification)
            rejected_total += file_reject
            needs_verification_total += file_needs_verification

    return LogIssuesSummary(
        files_analyzed=tuple(analyzed_names),
        dead_domains=tuple(dead_domains.most_common(10)),
        cloudflare_domains=tuple(cloudflare_domains.most_common(10)),
        rate_limit_429_count=rate_limit_429,
        unavailable_503_count=unavailable_503,
        prefilter_reasons=tuple(prefilter_reasons.most_common(10)),
        qualified_total=qualified_total,
        rejected_total=rejected_total,
        needs_verification_total=needs_verification_total,
    )


def format_log_summary(summary: LogIssuesSummary) -> str:
    """Render a concise Markdown diagnostics report from ``LogIssuesSummary``."""
    if not summary.files_analyzed:
        return "No log files found to analyze."

    lines: list[str] = [
        f"## Job Hunter Log Diagnostics ({len(summary.files_analyzed)} file(s))",
        f"- Files analyzed: {', '.join(summary.files_analyzed)}",
        (
            f"- Aggregate totals: qualified={summary.qualified_total}, "
            f"rejected={summary.rejected_total}, "
            f"needs_verification={summary.needs_verification_total}"
        ),
        (
            f"- Transient API errors: HTTP 429={summary.rate_limit_429_count}, "
            f"HTTP 503={summary.unavailable_503_count}"
        ),
    ]

    lines.append("\n### Top Dead / 404 / 410 / Expired Domains")
    if summary.dead_domains:
        for domain, count in summary.dead_domains:
            lines.append(f"- {domain}: {count}")
    else:
        lines.append("- (none)")

    lines.append("\n### Cloudflare / Bot Challenge Domains")
    if summary.cloudflare_domains:
        for domain, count in summary.cloudflare_domains:
            lines.append(f"- {domain}: {count}")
    else:
        lines.append("- (none)")

    lines.append("\n### Top Pre-filter Rejection Reasons")
    if summary.prefilter_reasons:
        for reason, count in summary.prefilter_reasons:
            lines.append(f"- {reason}: {count}")
    else:
        lines.append("- (none)")

    return "\n".join(lines)
