"""Host malloc tuning of the Gaudi backend (#404): when it applies and when it stays off (no card needed).

Each case runs in a fresh process, because the setting is process-wide and applied once."""
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="glibc mallopt")

CODE = "from turbomace.gaudi.runtime import tune_host_malloc as t; a = t(); print(a, t() == a)"


def _run(**env):
    full = {k: v for k, v in os.environ.items()
            if not k.startswith("MALLOC_") and k not in ("GLIBC_TUNABLES", "TM_GAUDI_MALLOC")}
    full.update(env)
    out = subprocess.run([sys.executable, "-c", CODE], env=full, capture_output=True, text=True, check=True)
    return out.stdout.split()


def test_tuned_by_default_and_once():
    assert _run() == ["True", "True"]


@pytest.mark.parametrize("env", [{"TM_GAUDI_MALLOC": "0"}, {"MALLOC_TRIM_THRESHOLD_": "131072"},
                                 {"MALLOC_MMAP_MAX_": "65536"}, {"MALLOC_MMAP_THRESHOLD_": "131072"},
                                 {"MALLOC_TOP_PAD_": "0"}, {"GLIBC_TUNABLES": "glibc.malloc.trim_threshold=131072"}])
def test_user_settings_win(env):
    assert _run(**env) == ["False", "True"]
