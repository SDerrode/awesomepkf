"""CLI entry point for NonLinear EPKF — delegates to awesomepkf.run_filter."""

from awesomepkf.run_filter import main as _main


def main() -> None:
    _main("epkf")


if __name__ == "__main__":
    main()
