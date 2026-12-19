"""Make the sibling ``sdlc-rag-mcp`` checkout importable, or skip the plugin tests."""

from __future__ import annotations

import sys
import unittest
from importlib.util import find_spec
from pathlib import Path

if find_spec("sdlc_rag_mcp") is None:
    _CORE_SRC = Path(__file__).resolve().parents[2] / "sdlc-rag-mcp" / "src"
    if not _CORE_SRC.is_dir():
        raise unittest.SkipTest("sdlc-rag-mcp is not installed and no sibling checkout was found")
    sys.path.insert(0, str(_CORE_SRC))
