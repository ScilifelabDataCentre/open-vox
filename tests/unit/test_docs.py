"""Guards on commands the docs tell users to run."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))]

# A `pytest -m <expr>` command, with the expression quoted or bare.
_MARK_EXPR = re.compile(r"""pytest\b[^\n`]*?-m\s+(?:"([^"]*)"|'([^']*)'|(\S+))""")


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_local_media_commands_do_not_select_live_tests(doc: Path) -> None:
    """A command-line ``-m`` replaces the ``-m 'not live'`` in addopts, so a
    documented ``-m local_media`` would also run the paid live tests. Any
    command selecting local_media must either exclude live or ask for it."""
    for m in _MARK_EXPR.finditer(doc.read_text(encoding="utf-8")):
        expr = next(g for g in m.groups() if g is not None)
        if "local_media" in expr:
            assert "live" in expr, f"{doc.name}: `{m.group(0)}` would also run live tests"
