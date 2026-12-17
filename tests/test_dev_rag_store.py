"""Offline unit tests for ChromaDevStore and incremental ProjectIndexer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from tools.dev_rag.config import DevRagConfig
from tools.dev_rag.indexer import IndexStats, ProjectIndexer
from tools.dev_rag.store import ChromaDevStore, SearchResult


class _InMemoryChromaCollection:
    """Minimal in-memory Chroma collection double for fast deterministic offline tests."""

    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}
        self.upsert_calls: list[list[str]] = []
        self.delete_calls: list[dict[str, Any]] = []

    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        self.upsert_calls.append(list(ids))
        for cid, doc, meta in zip(ids, documents, metadatas):
            self._records[cid] = {"document": doc, "metadata": dict(meta)}

    def delete(
        self,
        *,
        ids: list[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> None:
        self.delete_calls.append({"ids": ids, "where": where})
        if ids is not None:
            for cid in ids:
                self._records.pop(cid, None)
        elif where is not None:
            to_remove = [
                cid
                for cid, rec in self._records.items()
                if self._matches_where(rec["metadata"], where)
            ]
            for cid in to_remove:
                self._records.pop(cid, None)

    def get(
        self,
        *,
        include: list[str] | None = None,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del include
        ids: list[str] = []
        metadatas: list[dict[str, Any]] = []
        documents: list[str] = []
        for cid, rec in self._records.items():
            if where is not None and not self._matches_where(rec["metadata"], where):
                continue
            ids.append(cid)
            metadatas.append(dict(rec["metadata"]))
            documents.append(rec["document"])
        return {"ids": ids, "metadatas": metadatas, "documents": documents}

    def query(
        self,
        *,
        query_texts: list[str],
        n_results: int = 6,
        where: dict[str, Any] | None = None,
        include: list[str] | None = None,
    ) -> dict[str, Any]:
        del include
        q_tokens = set(query_texts[0].lower().split())
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for cid, rec in self._records.items():
            if where is not None and not self._matches_where(rec["metadata"], where):
                continue
            blob = f"{rec['metadata'].get('symbol', '')} {rec['document']}".lower()
            hits = sum(1 for tok in q_tokens if tok in blob)
            distance = 1.0 / (1.0 + hits)
            scored.append((distance, cid, rec))
        scored.sort(key=lambda item: (item[0], item[1]))
        top = scored[:n_results]
        return {
            "ids": [[item[1] for item in top]],
            "documents": [[item[2]["document"] for item in top]],
            "metadatas": [[dict(item[2]["metadata"]) for item in top]],
            "distances": [[item[0] for item in top]],
        }

    def count(self) -> int:
        return len(self._records)

    @staticmethod
    def _matches_where(meta: dict[str, Any], where: dict[str, Any]) -> bool:
        for key, cond in where.items():
            val = meta.get(key)
            if isinstance(cond, dict) and "$in" in cond:
                if val not in cond["$in"]:
                    return False
            elif val != cond:
                return False
        return True


class TestChromaDevStoreAndIndexer(unittest.TestCase):
    def test_incremental_index_upsert_skip_update_and_orphan_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "src").mkdir()
            (root / "tests").mkdir()
            (root / "docs").mkdir()
            (root / "logs").mkdir()

            runner_py = root / "src" / "runner.py"
            runner_py.write_text(
                "def alpha() -> int:\n    return 1\n\ndef beta() -> int:\n    return 2\n",
                encoding="utf-8",
            )
            test_py = root / "tests" / "test_runner.py"
            test_py.write_text(
                "def test_alpha() -> None:\n    assert True\n",
                encoding="utf-8",
            )
            (root / "docs" / "SYSTEM_REFERENCE.md").write_text(
                "# Ref\n\n## Runner\nHandles sessions.\n",
                encoding="utf-8",
            )
            (root / "AGENTS.md").write_text(
                "# Prefs\n\n## TDD\nWrite tests first.\n",
                encoding="utf-8",
            )
            (root / "logs" / "job-hunter-20261217.log").write_text(
                "2026-12-17 04:30:27 | INFO | root | Discovery summary: 5 selected\n",
                encoding="utf-8",
            )

            collection = _InMemoryChromaCollection()
            config = DevRagConfig(project_root=root)
            store = ChromaDevStore(collection=collection)
            indexer = ProjectIndexer(config=config, store=store)

            # 1. Initial full index adds all chunks.
            stats1 = indexer.index()
            self.assertIsInstance(stats1, IndexStats)
            self.assertEqual(stats1.files_scanned, 5)
            self.assertGreaterEqual(stats1.chunks_added, 6)
            self.assertEqual(stats1.chunks_updated, 0)
            self.assertEqual(stats1.chunks_deleted, 0)
            self.assertEqual(stats1.chunks_unchanged, 0)
            initial_count = store.count()
            self.assertEqual(initial_count, stats1.chunks_added)

            # 2. Immediate re-index with no edits skips every chunk (0 upserts, 0 deletes).
            collection.upsert_calls.clear()
            collection.delete_calls.clear()
            stats2 = indexer.index()
            self.assertEqual(stats2.chunks_added, 0)
            self.assertEqual(stats2.chunks_updated, 0)
            self.assertEqual(stats2.chunks_deleted, 0)
            self.assertEqual(stats2.chunks_unchanged, initial_count)
            self.assertEqual(collection.upsert_calls, [])
            self.assertEqual(collection.delete_calls, [])

            # 3. Modify alpha(), remove beta(), add gamma() -> exact incremental diff!
            runner_py.write_text(
                "def alpha() -> int:\n    return 999\n\ndef gamma() -> int:\n    return 3\n",
                encoding="utf-8",
            )
            stats3 = indexer.index()
            self.assertEqual(stats3.chunks_added, 1)    # gamma
            self.assertEqual(stats3.chunks_updated, 1)  # alpha
            self.assertEqual(stats3.chunks_deleted, 1)  # beta orphan removed
            self.assertEqual(stats3.chunks_unchanged, initial_count - 2)

            # 4. Delete test file -> its chunks are pruned as orphans.
            test_py.unlink()
            stats4 = indexer.index()
            self.assertEqual(stats4.chunks_deleted, 1)

    def test_indexer_strictly_ignores_secrets_profiles_pdfs_candidate_json_and_dbs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "src").mkdir()
            (root / "src" / "__pycache__").mkdir()
            (root / "pw_chrome_profile").mkdir()
            (root / ".cache").mkdir()

            (root / "src" / "clean.py").write_text("def ok() -> bool:\n    return True\n", encoding="utf-8")
            (root / "src" / "__pycache__" / "clean.cpython-312.pyc").write_bytes(b"\x00\x01")
            (root / "src" / "secret.pdf").write_bytes(b"%PDF-1.4")
            (root / "src" / "local.db").write_bytes(b"sqlite")
            (root / ".env").write_text("GEMINI_API_KEY=supersecret\n", encoding="utf-8")
            (root / "candidate.json").write_text('{"email":"private@example.com"}', encoding="utf-8")
            (root / "pw_chrome_profile" / "Cookies").write_text("cookie-secret", encoding="utf-8")
            (root / ".cache" / "seen_opportunities.db").write_bytes(b"sqlite")

            collection = _InMemoryChromaCollection()
            store = ChromaDevStore(collection=collection)
            config = DevRagConfig(
                project_root=root,
                include_dirs=("src", "pw_chrome_profile", ".cache"),
                include_files=(".env", "candidate.json"),
            )
            stats = ProjectIndexer(config=config, store=store).index()

            self.assertEqual(stats.files_scanned, 1)
            stored_hashes = store.get_existing_hashes()
            self.assertEqual(len(stored_hashes), 1)
            only_id = next(iter(stored_hashes.keys()))
            self.assertIn("src/clean.py", only_id)

    def test_store_query_filters_by_source_type_and_supports_delete_by_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "src").mkdir()
            (root / "tests").mkdir()
            (root / "docs").mkdir()
            (root / "src" / "guard.py").write_text(
                "def check_guardrail() -> bool:\n    return True\n",
                encoding="utf-8",
            )
            (root / "tests" / "test_guard.py").write_text(
                "def test_guardrail() -> None:\n    assert True\n",
                encoding="utf-8",
            )
            (root / "docs" / "SYSTEM_REFERENCE.md").write_text(
                "# Ref\n\n## Guardrail\nBlocks submit clicks.\n",
                encoding="utf-8",
            )

            collection = _InMemoryChromaCollection()
            store = ChromaDevStore(collection=collection)
            ProjectIndexer(config=DevRagConfig(project_root=root), store=store).index()

            code_only = store.query("guardrail", source_types=["code"], top_k=5)
            self.assertTrue(len(code_only) >= 1)
            self.assertIsInstance(code_only[0], SearchResult)
            self.assertTrue(all(r.source_type == "code" for r in code_only))

            multi_types = store.query("guardrail", source_types=["code", "doc"], top_k=5)
            self.assertTrue(all(r.source_type in {"code", "doc"} for r in multi_types))

            deleted = store.delete_by_paths(["src/guard.py"])
            self.assertEqual(deleted, 1)
            self.assertEqual(store.query("guardrail", source_types=["code"], top_k=5), [])


if __name__ == "__main__":
    unittest.main()
