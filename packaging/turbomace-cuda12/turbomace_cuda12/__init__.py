"""The CUDA 12 build of TurboMACE's extension module, for use with a CUDA 12 build of PyTorch.

Installed with ``pip install "turbomace[cuda12]"``; ``import turbomace`` picks ``_core_cuda12`` up by itself
(``turbomace/_core_loader.py``). Nothing here is meant to be imported directly.
"""

__version__ = "0.1.0"
