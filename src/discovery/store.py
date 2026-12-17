"""SQLite-backed persistent store for tracking already-seen opportunities."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from src.discovery.base import normalize_opportunity_url
from src.models import Opportunity

DEFAULT_SEEN_DB_PATH = Path(".cache/seen_opportunities.db")


class SeenOpportunityStore:
    """Persists qualified opportunity URLs and IDs so accepted listings are not duplicated."""

    def __init__(self, db_path: Path = DEFAULT_SEEN_DB_PATH) -> None:
        self._db_path = db_path
        self._init_db()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        return sqlite3.connect(str(self._db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS seen_opportunities (
                    canonical_key TEXT PRIMARY KEY,
                    opportunity_id TEXT NOT NULL,
                    normalized_url TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL,
                    last_seen_at TEXT NOT NULL,
                    last_fit_score INTEGER,
                    last_decision TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_seen_opportunity_id
                ON seen_opportunities (opportunity_id)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_seen_normalized_url
                ON seen_opportunities (normalized_url)
                """
            )

    def is_seen(self, opportunity: Opportunity) -> bool:
        """Return True if this opportunity's normalized URL or ID has been recorded."""
        normalized_url = normalize_opportunity_url(opportunity.apply_url)
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM seen_opportunities
                WHERE normalized_url = ? OR opportunity_id = ?
                LIMIT 1
                """,
                (normalized_url, opportunity.id),
            ).fetchone()
            return row is not None

    def filter_unseen(
        self,
        opportunities: Sequence[Opportunity],
    ) -> tuple[list[Opportunity], int]:
        """Return ``(unseen_opportunities, skipped_count)``."""
        unseen: list[Opportunity] = []
        skipped = 0
        for opp in opportunities:
            if self.is_seen(opp):
                skipped += 1
            else:
                unseen.append(opp)
        return unseen, skipped

    def mark_seen(
        self,
        opportunity: Opportunity,
        *,
        fit_score: int | None = None,
        decision: str = "",
    ) -> None:
        """Insert or update an opportunity record after evaluation."""
        now = datetime.now(timezone.utc).isoformat()
        normalized_url = normalize_opportunity_url(opportunity.apply_url)
        canonical_key = normalized_url or opportunity.id

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO seen_opportunities (
                    canonical_key,
                    opportunity_id,
                    normalized_url,
                    source_name,
                    title,
                    first_seen_at,
                    last_seen_at,
                    last_fit_score,
                    last_decision
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(canonical_key) DO UPDATE SET
                    last_seen_at = excluded.last_seen_at,
                    last_fit_score = COALESCE(excluded.last_fit_score, seen_opportunities.last_fit_score),
                    last_decision = CASE
                        WHEN excluded.last_decision != '' THEN excluded.last_decision
                        ELSE seen_opportunities.last_decision
                    END
                """,
                (
                    canonical_key,
                    opportunity.id,
                    normalized_url,
                    opportunity.source_name,
                    opportunity.title,
                    now,
                    now,
                    fit_score,
                    decision,
                ),
            )

    def count(self) -> int:
        """Return total number of recorded opportunities."""
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM seen_opportunities").fetchone()
            return int(row[0]) if row else 0
