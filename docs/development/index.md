# Developer guide

Use the repository [contributing guide](https://github.com/SMTG-Bham/TurboMACE/blob/main/CONTRIBUTING.md) for development environments, code conventions and tests. The [build tools](https://github.com/SMTG-Bham/TurboMACE/tree/main/build_tools) cover compiler and backend setup. The [benchmark guide](https://github.com/SMTG-Bham/TurboMACE/tree/main/bench) explains controlled runs and generated reports.

From the repository root, build the site with Python 3.12:

```bash
python -m pip install -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs docs/_build/html
```

Open `docs/_build/html/index.html`. The build reads API docstrings and mocks compiled and optional modules. It checks the reference against each public module’s exports and locally defined public functions, classes, public methods, named constants and type aliases. Re-exported objects can share one entry. To update the capability table after a backend change, regenerate its marked block with `python -m turbomace._capabilities` and run the capability tests. Check generated benchmark tables with `python -m bench.report --check`. CUDA dispersion qualification builds can enable `-Ccmake.define.TURBOMACE_BUILD_DISPERSION_TESTS=ON`.
