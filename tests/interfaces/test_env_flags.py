"""``turbomace._env`` parses switches exactly as the inline expressions it replaced (no strip, no prefix match)."""

import os

import pytest

from turbomace import _env

VALUES = [None, "", "0", "1", " 0", "0 ", "00", "01", "true", "2"]


@pytest.mark.parametrize("value", VALUES)
def test_helpers_match_the_inline_expressions(monkeypatch, value):
    name = "TM_TEST_ENV_FLAG"
    if value is None:
        monkeypatch.delenv(name, raising=False)
    else:
        monkeypatch.setenv(name, value)
    assert _env.env_str(name) == os.environ.get(name, "")
    assert _env.env_off(name) == (os.environ.get(name, "") == "0")
    assert (not _env.env_off(name)) == (os.environ.get(name, "1") != "0")  # default-on spelling, e.g. TM_NL_PAR
    assert _env.env_is(name, "1") == (os.environ.get(name, "") == "1")
    assert _env.env_set(name) == bool(os.environ.get(name))


def test_helpers_read_the_environment_on_every_call(monkeypatch):
    monkeypatch.setenv("TM_TEST_ENV_FLAG", "0")
    assert _env.env_off("TM_TEST_ENV_FLAG")
    monkeypatch.setenv("TM_TEST_ENV_FLAG", "1")
    assert not _env.env_off("TM_TEST_ENV_FLAG") and _env.env_is("TM_TEST_ENV_FLAG", "1")
