"""Embedded ChromaDB persistent vector store for the local Development RAG."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.dev_rag.chunkers import RagChunk, SourceType
from tools.dev_rag.config import DEFAULT_CHROMA_DIR, DEFAULT_COLLECTION_NAME


@dataclass(frozen=True)
class SearchResult:
    """Single retrieved chunk with similarity distance and source metadata."""

    chunk_id: str
    source_type: SourceType
    path: str
    symbol: str
    line_start: int
    line_end: int
    content: str
    distance: float


class ChromaDevStore:
    """Wraps an embedded ChromaDB ``PersistentClient`` collection using local embeddings."""

    def __init__(
        self,
        *,
        chroma_dir: Path = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        collection: Any | None = None,
    ) -> None:
        self._chroma_dir = chroma_dir
        self._collection_name = collection_name
        if collection is not None:
            self._client: Any = None
            self._collection: Any = collection
        else:
            self._chroma_dir.mkdir(parents=True, exist_ok=True)
            import chromadb  # Lazy import keeps offline unit tests fast and decoupled.

            self._client = chromadb.PersistentClient(path=str(self._chroma_dir))
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name
            )

    def upsert_chunks(self, chunks: Sequence[RagChunk]) -> int:
        """Insert or update ``chunks`` in ChromaDB and return number of upserted records."""
        if not chunks:
            return 0
        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.content for c in chunks],
            metadatas=[
                {
                    "source_type": c.source_type,
                    "path": c.path,
                    "symbol": c.symbol,
                    "line_start": c.line_start,
                    "line_end": c.line_end,
                    "content_hash": c.content_hash,
                }
                for c in chunks
            ],
        )
        return len(chunks)

    def delete_by_ids(self, ids: Sequence[str]) -> int:
        """Delete records matching ``ids`` and return count requested for deletion."""
        id_list = list(ids)
        if not id_list:
            return 0
        self._collection.delete(ids=id_list)
        return len(id_list)

    def delete_by_paths(self, paths: Sequence[str]) -> int:
        """Delete all chunks originating from any relative path in ``paths``."""
        path_list = [p for p in paths if p]
        if not path_list:
            return 0
        where: dict[str, Any] = (
            {"path": path_list[0]}
            if len(path_list) == 1
            else {"path": {"$in": path_list}}
        )
        existing = self._collection.get(where=where, include=[])
        matched_ids = list(existing.get("ids") or ())
        if not matched_ids:
            return 0
        self._collection.delete(ids=matched_ids)
        return len(matched_ids)

    def get_existing_hashes(self) -> dict[str, str]:
        """Return ``{chunk_id: content_hash}`` for every chunk currently in the collection."""
        data = self._collection.get(include=["metadatas"])
        ids = data.get("ids") or ()
        metadatas = data.get("metadatas") or ()
        hashes: dict[str, str] = {}
        for cid, meta in zip(ids, metadatas):
            meta_dict = meta if isinstance(meta, dict) else {}
            hashes[str(cid)] = str(meta_dict.get("content_hash", ""))
        return hashes

    def query(
        self,
        query_text: str,
        *,
        source_types: Sequence[str] | None = None,
        top_k: int = 6,
    ) -> list[SearchResult]:
        """Search indexed chunks by semantic similarity, optionally filtered by ``source_types``."""
        if not query_text.strip() or top_k <= 0:
            return []
        total = self.count()
        if total == 0:
            return []

        where: dict[str, Any] | None = None
        if source_types:
            cleaned_types = [st.strip().lower() for st in source_types if st and st.strip()]
            if len(cleaned_types) == 1:
                where = {"source_type": cleaned_types[0]}
            elif len(cleaned_types) > 1:
                where = {"source_type": {"$in": cleaned_types}}

        n_results = min(top_k, total)
        raw = self._collection.query(
            query_texts=[query_text],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids_row = (raw.get("ids") or [[]])[0]
        docs_row = (raw.get("documents") or [[]])[0]
        metas_row = (raw.get("metadatas") or [[]])[0]
        dists_row = (raw.get("distances") or [[]])[0]

        results: list[SearchResult] = []
        for cid, doc, meta, dist in zip(ids_row, docs_row, metas_row, dists_row):
            meta_dict = meta if isinstance(meta, dict) else {}
            raw_type = str(meta_dict.get("source_type", "code"))
            source_type: SourceType = (
                raw_type if raw_type in {"code", "test", "doc", "log"} else "code"  # type: ignore[assignment]
            )
            results.append(
                SearchResult(
                    chunk_id=str(cid),
                    source_type=source_type,
                    path=str(meta_dict.get("path", "")),
                    symbol=str(meta_dict.get("symbol", "")),
                    line_start=int(meta_dict.get("line_start", 1)),
                    line_end=int(meta_dict.get("line_end", 1)),
                    content=str(doc or ""),
                    distance=float(dist),
                )
            )
        return results

    def count(self) -> int:
        """Return total number of chunks currently stored in ChromaDB."""
        return int(self._collection.count())
