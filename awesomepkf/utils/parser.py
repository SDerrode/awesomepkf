import argparse
import warnings


def int_ge_1(value: str) -> int:
    """Parse *value* as ``int`` and verify it is ≥ 1."""
    try:
        ivalue = int(value)
    except (TypeError, ValueError) as e:
        raise argparse.ArgumentTypeError(f"{value!r} is not a valid integer") from e

    if ivalue < 1:
        raise argparse.ArgumentTypeError(f"{value} must be an integer ≥ 1")

    return ivalue


# ---------------------------------------------------------------------------
# Optional options configuration
# ---------------------------------------------------------------------------

_OPTION_CONFIG: dict[str, dict[str, object]] = {
    "N": {
        "type": int_ge_1,
        "default": None,
        "help": "Number of samples to process (default: None)",
    },
    "n-particles": {
        "type": int_ge_1,
        "default": 300,
        "help": "Number of particles to use (default: 300)",
    },
    "s-key": {
        "type": int,
        "default": None,
        "help": "Random generator seed (default: None)",
    },
    "linear-model-name": {
        "type": str,
        "default": None,
        "help": "Linear model to use (default: None)",
    },
    "sigma-set": {
        "choices": ["wan2000", "cpkf", "lerner2002", "ito2000"],
        "default": "wan2000",
        "help": "Sigma points set for UPKF (default: wan2000)",
    },
    "nonlinear-model-name": {
        "type": str,
        "default": None,
        "help": "Nonlinear model to use (default: None)",
    },
    "data-filename": {
        "type": str,
        "default": None,
        "help": "Path to the trajectory file (default: None)",
    },
    "without-x": {
        "action": "store_true",
        "help": "Do not save the true state X (default: False)",
    },
    "filter": {
        "choices": ["EPKF", "UPKF", "PPF", "UKF", "PKF"],
        "default": None,
        "help": "Filter type to use (default: None)",
    },
}
_AVAILABLE_OPTIONS = tuple(_OPTION_CONFIG)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def add_arguments(
    parser: argparse.ArgumentParser, list_options: list[str], *, output_options: bool = True,
) -> None:
    """
    Add arguments to an ``ArgumentParser``.

    Parameters
    ----------
    parser : argparse.ArgumentParser
        The parser to enrich.
    list_options : list[str]
        Names of the optional options to add (keys of ``_OPTION_CONFIG``).
    output_options : bool, optional
        Also add ``--plot`` and ``--save-history`` (default ``True``).

    Raises
    ------
    None — unknown keys emit a ``UserWarning`` instead of being
    silently ignored.
    """

    # --- Always-available options ---
    parser.add_argument(
        "--verbose",
        type=int,
        choices=range(0, 3),
        default=0,
        help="Verbosity level (0=silent, 2=maximum, default=0)",
    )
    if output_options:
        parser.add_argument(
            "--plot",
            action="store_true",
            help="Save the plots to disk (default: False)",
        )
        parser.add_argument(
            "--save-history",
            action="store_true",
            help="Save the parameter trace to disk (default: False)",
        )

    # --- Configurable optional options ---
    for opt in list_options:
        if opt not in _OPTION_CONFIG:
            # FIX: unknown option → explicit warning instead of silently ignoring
            warnings.warn(
                f"add_arguments: unknown option {opt!r} ignored "
                f"(available options: {_AVAILABLE_OPTIONS})",
                UserWarning,
                stacklevel=2,
            )
            continue

        kwargs = _OPTION_CONFIG[opt].copy()
        # FIX: dest=opt removed — argparse infers it automatically from --opt
        parser.add_argument(f"--{opt}", **kwargs)
