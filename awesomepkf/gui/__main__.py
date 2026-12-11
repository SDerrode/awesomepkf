"""Entry point for ``python -m prg.gui``.

Supports three modes:

    python -m prg.gui                       launch the GUI
    python -m prg.gui --config setup.toml   launch the GUI pre-loaded with setup.toml
    python -m prg.gui --config setup.toml --no-gui
                                            run setup.toml headless and exit
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="prg.gui",
        description="awesomepkf — Pairwise Kalman Filter GUI",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to a TOML config file (filter + model + overrides).",
    )
    p.add_argument(
        "--no-gui",
        action="store_true",
        help="Run --config in headless mode (no GUI). Requires --config.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.no_gui and args.config is None:
        print("error: --no-gui requires --config", file=sys.stderr)
        return 2

    if args.no_gui:
        from prg.gui.headless import run_headless

        return run_headless(args.config)

    # GUI mode — import lazily so that --no-gui works on machines without a display.
    from prg.gui.app import run_gui

    return run_gui(initial_config=args.config)


if __name__ == "__main__":
    sys.exit(main())
