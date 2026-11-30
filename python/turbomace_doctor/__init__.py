"""Installation diagnostics for TurboMACE (``turbomace version``, ``turbomace doctor``, ``turbomace bench <name>``; #556).

This package is separate from :mod:`turbomace` on purpose: importing it never loads the compiled extension, so it
runs in an environment where ``import turbomace`` fails.
"""

from .cli import main

__all__ = ["main"]
