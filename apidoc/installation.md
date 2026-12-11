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
| `pretty` | `rich` | coloured tables in the console (plain text without it) |
| `encodings` | `chardet` | reading data files that are not UTF-8 (latin-1 is assumed without it) |
| `nn` | `torch` | the neural-network model of the paper's real-data experiment |
| `gui` | `PyQt6`, `tomli-w` | the PyQt6 interface, launched with `awesomepkf-gui` or `python -m awesomepkf.gui` |
| `dev` | `pytest`, `pytest-cov`, `tomli-w` | running the test suite |
| `gui-test` | `gui` + `dev` + `pytest-qt` | running the GUI tests |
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

numpy ≥ 1.25, scipy, matplotlib, pandas, sympy ≥ 1.14 (plus tomli on Python < 3.11). Public
names are imported lazily, so `import awesomepkf` stays fast and only the parts you use load
their dependencies (sympy for the nonlinear models, matplotlib for plots…).

## Building this documentation

```bash
pip install -e ".[docs]"
mkdocs serve          # live preview on http://127.0.0.1:8000
mkdocs build --strict # what CI runs
```
