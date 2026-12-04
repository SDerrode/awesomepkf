# Installation

awesomepkf requires **Python 3.10 or later** and is tested on Python 3.10 to 3.14.

## From PyPI (recommended)

```bash
pip install awesomepkf
```

The package is imported as `awesomepkf`:

```python
import awesomepkf
print(awesomepkf.__version__)
```

!!! warning "Former name `prg`"
    Before 2.18.0 the package was imported as `prg`. That name still works, with a
    `DeprecationWarning`, and will be removed in 3.0: replace `import prg` / `from prg...`
    by `import awesomepkf` / `from awesomepkf...`.

## Optional extras

| Extra | Installs | For |
|---|---|---|
| `nn` | `torch` | the neural-network model of the paper's real-data experiment |
| `gui` | `PyQt6`, `tomli-w`, `pytest-qt` | the PyQt6 interface (not part of the published package) and its tests |
| `dev` | `pytest`, `pytest-cov`, `tomli-w` | running the test suite |
| `notebooks` | `nbmake`, `ipykernel` | executing the tutorial notebooks |
| `docs` | `mkdocs-material`, `mkdocstrings[python]` | building this documentation |
| `all` | everything above except `docs` | |

```bash
pip install "awesomepkf[nn]"
```

## From source

```bash
git clone https://github.com/SDerrode/awesomepkf.git
cd awesomepkf
pip install -e ".[dev]"
pytest awesomepkf/tests
```

The [paper-reproduction scripts](reproducibility.md) and the [tutorial notebooks](tutorials.md)
are not shipped in the wheel: run them from a clone of the repository.

## Dependencies

numpy, scipy, matplotlib, pandas, rich, chardet, sympy (plus tomli on Python < 3.11). Public
names are imported lazily, so `import awesomepkf` stays fast and only the parts you use load
their dependencies (sympy for the nonlinear models, matplotlib for plots…).

## Building this documentation

```bash
pip install -e ".[docs]"
mkdocs serve          # live preview on http://127.0.0.1:8000
mkdocs build --strict # what CI runs
```
