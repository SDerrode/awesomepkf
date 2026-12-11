"""Session config (TOML) — thin re-export of :mod:`awesomepkf.utils.session`.

The implementation moved to the tracked, PyQt-free :mod:`awesomepkf.utils.session`
so that the shipped ``--config`` CLI feature (see :mod:`awesomepkf.run_filter`) does
not depend on this gitignored GUI package. This module is kept only so that
existing GUI imports keep working unchanged::

    from awesomepkf.gui.session import SessionConfig, load_config, save_config
"""

from awesomepkf.utils.session import SessionConfig, load_config, save_config

__all__ = ["SessionConfig", "load_config", "save_config"]
