"""Environment switches (``TM_*``) of the Python front end.

Every helper reads the variable on each call (tests set switches with ``monkeypatch``) and compares the raw string
exactly: no stripping, no case folding, no prefix match, so ``" 0"`` and ``"00"`` are not ``"0"``. Switches that strip
or match a prefix keep their own inline parsing.
"""

from __future__ import annotations

import os


def env_str(name: str) -> str:
    """The value of ``name``, ``""`` when unset."""
    return os.environ.get(name, "")


def env_is(name: str, value: str) -> bool:
    """Whether ``name`` is exactly ``value``."""
    return os.environ.get(name, "") == value


def env_off(name: str) -> bool:
    """Whether ``name`` is exactly ``"0"``: the off switch of a default-on path (the A/B convention)."""
    return os.environ.get(name, "") == "0"


def env_set(name: str) -> bool:
    """Whether ``name`` is set to a non-empty value (``TM_DEBUG``)."""
    return bool(os.environ.get(name))
