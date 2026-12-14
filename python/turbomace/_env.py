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


_ENV_KEYS: dict = {}
_ENV = os.environ
_ENV_DATA = getattr(_ENV, "_data", None)
_ENV_DEC = getattr(_ENV, "decodevalue", None)
_ENV_ENC = getattr(_ENV, "encodekey", None)


def env_get(name: str):
    """``os.environ.get(name)`` (``None`` when unset) for the per-call hot paths: the mapping's own dict with the key
    encoded once, about a tenth of the host time of ``os.environ.get`` (its key encoding and the ``Mapping.get``
    frames); the same value, read on every call (``monkeypatch.setenv`` changes it at once)."""
    if os.environ is not _ENV or _ENV_DATA is None or _ENV_DEC is None or _ENV_ENC is None:
        return os.environ.get(name)
    k = _ENV_KEYS.get(name)
    if k is None:
        k = _ENV_KEYS[name] = _ENV_ENC(name)
    v = _ENV_DATA.get(k)
    return None if v is None else _ENV_DEC(v)
