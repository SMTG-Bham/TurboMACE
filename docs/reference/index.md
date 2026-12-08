# Reference

```{toctree}
:maxdepth: 1

api
configuration
capabilities
```

- {doc}`api`: every public class and function, generated from the docstrings.
- {doc}`capabilities`: which feature works on which backend (CPU, CUDA, HIP, Metal) and frontend, the
  intentional boundaries and the known gaps; checked by a test.
- {doc}`configuration`: options of `load` and the engine, environment variables, the warnings for slower
  fallbacks, and build options.

The `turbomace` command (`version`, `doctor`, `bench`) is described in {doc}`../getting-started/installation`.
The command-line tool `turbomace-export` is described in {doc}`../guide/export`; `turbomace-ipi`, the i-PI socket
client, in the path-integral guide ("Driving i-PI with TurboMACE forces").
