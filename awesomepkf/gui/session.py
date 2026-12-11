"""Session config (TOML) — thin re-export of :mod:`prg.utils.session`.

The implementation moved to the tracked, PyQt-free :mod:`prg.utils.session`
so that the shipped ``--config`` CLI feature (see :mod:`prg.run_filter`) does
not depend on this gitignored GUI package. This module is kept only so that
existing GUI imports keep working unchanged::

    from prg.gui.session import SessionConfig, load_config, save_config
"""

from prg.utils.session import SessionConfig, load_config, save_config

__all__ = ["SessionConfig", "load_config", "save_config"]
