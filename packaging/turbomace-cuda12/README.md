# turbomace-cuda12

The CUDA 12 build of [TurboMACE](https://github.com/SMTG-Bham/TurboMACE)'s GPU engine, for a CUDA 12 build of
PyTorch on Linux x86_64. The `turbomace` wheel's GPU engine is built with CUDA 13, which matches PyPI's default
PyTorch; install this add-on when your PyTorch is a CUDA 12 build (for example from
`https://download.pytorch.org/whl/cu126`):

```bash
pip install "turbomace[cuda12]"
```

`import turbomace` then uses it by itself. It needs an NVIDIA GPU of compute capability 8.0 or newer and a driver
that supports CUDA 12. `turbomace doctor` reports which engine was loaded. Documentation:
https://turbomace.readthedocs.io/en/latest/
