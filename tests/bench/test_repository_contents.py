"""Raw results, experiments and unlinked reports belong in the TurboMACE data store, not in this repository."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _tracked(*paths):
    if not (ROOT / ".git").exists():
        pytest.skip("needs a git checkout")
    out = subprocess.run(["git", "ls-files", "-z", "--", *paths], cwd=ROOT, capture_output=True, text=True, check=True)
    return {p for p in out.stdout.split("\0") if p and (ROOT / p).exists()}


def test_baselines_are_reports_linked_from_the_public_docs():
    linked = set()
    for page in _tracked("README.md", "docs", "proofs/README.md"):
        if page.endswith((".md", ".rst")):
            linked.update(re.findall(r"bench/baselines/[\w./-]+?\.md", (ROOT / page).read_text(encoding="utf-8")))
    extra = sorted(_tracked("bench/baselines") - linked)
    assert not extra, f"link these reports from the docs or move them to the data store: {extra}"


def test_archives_and_experiments_are_not_tracked():
    extra = sorted(_tracked("archive", "scripts/experiments"))
    assert not extra, f"move these to the data store: {extra}"
