"""MkDocs hooks: generate the model catalogue and the CLI reference at build time.

Both pages are written from the installed library, so they cannot drift from the code:

* ``models.md``: the marker ``<!-- model-catalogue -->`` is replaced by one section per
  model of the registries ``ModelFactoryLinear`` / ``ModelFactoryNonLinear`` (dimensions,
  kind, equations from ``latex_model()``).
* ``cli.md``: every marker ``<!-- cli-help: <command> <module> -->`` is replaced by the
  ``--help`` output of that command.

Registered in ``mkdocs.yml`` under ``hooks:``.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

_CLI_MARKER = re.compile(r"<!-- cli-help: (?P<cmd>\S+) (?P<module>\S+) -->")
_CATALOGUE_MARKER = "<!-- model-catalogue -->"


# ----------------------------------------------------------------------
# Model catalogue
# ----------------------------------------------------------------------


def _kind(params: dict) -> str:
    if params.get("augmented"):
        return "augmented (classical model rewritten as a pairwise one)"
    if params.get("pairwiseModel"):
        return "pairwise"
    return "classical (Markov in X alone)"


def _bmatrix(m) -> str:
    import numpy as np

    rows = np.atleast_2d(np.asarray(m, dtype=float))
    body = r" \\ ".join(" & ".join(f"{v:.4g}" for v in row) for row in rows)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def _sigma_latex(model) -> str:
    """Covariance (Sigma) parametrisation of a linear pairwise model, and the transition it induces."""
    lines = [rf"\Sigma^{{xx}} &= {_bmatrix(model.sxx)}, \quad \Sigma^{{yy}} = {_bmatrix(model.syy)} \\[6pt]"]
    lines += [rf"{k} &= {_bmatrix(getattr(model, k))} \\[6pt]" for k in "abcde"]
    lines.append(rf"\mathbf{{A}} &= {_bmatrix(model.A)}")
    return "\\begin{aligned}\n" + "\n".join(lines) + "\n\\end{aligned}"


def _latex(model) -> str:
    try:
        tex = model.latex_model()
    except Exception as exc:  # the page must still build if one model cannot render
        if all(hasattr(model, k) for k in ("sxx", "syy", "a", "b", "c", "d", "e", "A")):
            return f"$$\n{_sigma_latex(model)}\n$$"
        return f"*Equations unavailable ({type(exc).__name__}).*"
    # `align` is a top-level environment; MathJax needs `aligned` inside a $$ block.
    tex = tex.replace(r"\begin{align}", r"\begin{aligned}").replace(r"\end{align}", r"\end{aligned}")
    return f"$$\n{tex.strip()}\n$$"


def _model_section(name: str, model) -> str:
    params = model.get_params()
    doc = (type(model).__doc__ or "").strip()
    # Registry-built models share a generic class docstring: only keep model-specific ones.
    if type(model).__name__.startswith("_") or type(model).__module__.endswith(("_amq", "_sigma")):
        doc = ""
    summary = doc.split("\n\n")[0].replace("\n", " ") if doc else ""
    lines = [
        f"### `{name}`",
        "",
        f"- **Dimensions:** `dim_x = {params['dim_x']}`, `dim_y = {params['dim_y']}`",
        f"- **Kind:** {_kind(params)}",
    ]
    if summary:
        lines.append(f"- **Description:** {summary}")
    lines += ["", '??? note "Equations"', ""]
    lines += ["    " + ln if ln else "" for ln in _latex(model).splitlines()]
    lines.append("")
    return "\n".join(lines)


def _catalogue() -> str:
    from awesomepkf.models.linear import ModelFactoryLinear
    from awesomepkf.models.nonlinear import ModelFactoryNonLinear

    out = []
    for title, factory in (("Linear models", ModelFactoryLinear), ("Nonlinear models", ModelFactoryNonLinear)):
        names = sorted(factory.list_models())
        out += [f"## {title}", "", f"{len(names)} models, created with `{factory.__name__}.create(name)`.", ""]
        out += ["| Model | `dim_x` | `dim_y` | Kind |", "|---|---|---|---|"]
        models = {n: factory.create(n) for n in names}
        for n, m in models.items():
            p = m.get_params()
            out.append(f"| [`{n}`](#{n.lower()}) | {p['dim_x']} | {p['dim_y']} | {_kind(p).split(' (')[0]} |")
        out.append("")
        out += [_model_section(n, m) for n, m in models.items()]
    return "\n".join(out)


# ----------------------------------------------------------------------
# CLI help
# ----------------------------------------------------------------------


def _cli_help(cmd: str, module: str) -> str:
    env = {**os.environ, "COLUMNS": "100", "NO_COLOR": "1", "MPLBACKEND": "Agg"}
    # `cmd` is a console script, or "python" for a module only runnable with `python -m`.
    exe = None if cmd == "python" else shutil.which(cmd, path=str(Path(sys.executable).parent))
    args = [exe, "--help"] if exe else [sys.executable, "-m", module, "--help"]
    out = subprocess.run(args, capture_output=True, text=True, env=env, check=True, timeout=120).stdout
    if not exe and cmd != "python":
        out = out.replace(f"python -m {module}", cmd)
    return f"```text\n{out.rstrip()}\n```"


# ----------------------------------------------------------------------
# Hook entry point
# ----------------------------------------------------------------------


def on_page_markdown(markdown: str, page, config, files) -> str:
    if _CATALOGUE_MARKER in markdown:
        markdown = markdown.replace(_CATALOGUE_MARKER, _catalogue())
    return _CLI_MARKER.sub(lambda m: _cli_help(m["cmd"], m["module"]), markdown)
