"""Symbol-aware hybrid retriever over ChromaDevStore results."""

from __future__ import annotations

import re
from collections.abc import Sequence

from tools.dev_rag.store import ChromaDevStore, SearchResult

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_./:-]*|\b\d{3,4}\b")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "where",
        "what",
        "when",
        "how",
        "why",
        "are",
        "was",
        "were",
        "does",
        "called",
        "used",
        "find",
        "show",
    }
)

_EXACT_SYMBOL_BOOST = 0.45
_TOKEN_SYMBOL_BOOST = 0.25
_TOKEN_CONTENT_BOOST = 0.08
_MAX_TOTAL_BOOST = 0.85


def extract_query_tokens(query: str) -> tuple[str, ...]:
    """Extract informative symbol/code tokens (including identifiers & HTTP codes) from ``query``."""
    tokens: list[str] = []
    seen: set[str] = set()
    for match in _TOKEN_RE.findall(query):
        cleaned = match.strip(".:/-")
        if len(cleaned) < 2:
            continue
        lowered = cleaned.lower()
        if lowered in _STOPWORDS or lowered in seen:
            continue
        seen.add(lowered)
        tokens.append(lowered)
    return tuple(tokens)


def compute_rerank_score(result: SearchResult, tokens: Sequence[str]) -> float:
    """Compute effective ranking distance (lower is better) combining vector distance & keyword boost."""
    if not tokens:
        return result.distance

    symbol_lower = result.symbol.lower()
    path_lower = result.path.lower()
    content_lower = result.content.lower()

    boost = 0.0
    for tok in tokens:
        if tok == symbol_lower or symbol_lower.endswith(f".{tok}"):
            boost += _EXACT_SYMBOL_BOOST
        elif tok in symbol_lower:
            boost += _TOKEN_SYMBOL_BOOST
        elif tok in path_lower or tok in content_lower:
            boost += _TOKEN_CONTENT_BOOST

    return result.distance - min(boost, _MAX_TOTAL_BOOST)


class DevRetriever:
    """Retrieves top project chunks with lightweight exact-symbol and keyword reranking."""

    def __init__(self, store: ChromaDevStore) -> None:
        self._store = store

    def search(
        self,
        query: str,
        *,
        source_types: Sequence[str] | None = None,
        top_k: int = 6,
    ) -> list[SearchResult]:
        """Fetch ``max(top_k * 2, top_k)`` vector candidates, boost symbol hits, return top ``top_k``."""
        if not query.strip() or top_k <= 0:
            return []

        candidate_k = max(top_k * 2, top_k)
        candidates = self._store.query(
            query,
            source_types=source_types,
            top_k=candidate_k,
        )
        if not candidates:
            return []

        tokens = extract_query_tokens(query)
        ranked = sorted(
            candidates,
            key=lambda res: (compute_rerank_score(res, tokens), res.distance, res.chunk_id),
        )
        return ranked[:top_k]


def format_results(results: Sequence[SearchResult]) -> str:
    """Format retrieved chunks into concise context blocks for coding agents."""
    if not results:
        return "No matching project context found."

    blocks: list[str] = []
    for res in results:
        header = f"[{res.source_type}] {res.path}:{res.line_start}-{res.line_end} ({res.symbol})"
        blocks.append(f"{header}\n{res.content}")
    return "\n\n---\n\n".join(blocks)
