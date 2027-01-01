"""File and DataFrame I/O helpers (CSV/TSV/Parquet/JSON/Excel readers, writers, generators)."""

from __future__ import annotations

import csv
from collections.abc import Generator
from pathlib import Path

import numpy as np

from awesomepkf.utils.lazy import lazy_import

pd = lazy_import("pandas")

__all__ = [
    "data_to_dataframe",
    "file_data_generator",
    "name_analysis",
    "read_unknown_file",
    "save_dataframe_to_csv",
]


# ----------------------------------------------------------------------
# DataFrame I/O
# ----------------------------------------------------------------------
def save_dataframe_to_csv(
    df: pd.DataFrame,
    filepath: str | Path,
    index: bool = False,
) -> None:
    """
    Save a DataFrame to a UTF-8 CSV file.

    Parent directories are created automatically if they do not exist.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save.
    filepath : str or Path
        Destination file path.
    index : bool, optional
        Whether to write the row index (default ``False``).

    Raises
    ------
    Exception
        Any I/O error encountered during writing is logged and re-raised.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    # FIX: bare try/except with raise removed (added nothing)
    # Default float format: the shortest text that reads back to the same number.
    df.to_csv(path, encoding="utf-8", index=index)


def data_to_dataframe(
    listData: list[tuple],
    dim_x: int,
    dim_y: int,
    withoutX: bool = False,
) -> pd.DataFrame:
    """
    Convert a list of PKF/UKF output tuples to a pandas DataFrame.

    Each tuple is expected to be ``(idx, x_array, y_array)``. Columns are
    named ``X0, X1, ..., Y0, Y1, ...`` depending on ``withoutX``.

    Parameters
    ----------
    listData : list of tuple
        List of ``(idx, x_array, y_array)`` tuples.
    dim_x : int
        Expected dimension of the state vector ``x``.
    dim_y : int
        Expected dimension of the observation vector ``y``.
    withoutX : bool, optional
        If ``True``, only Y columns are included (default ``False``).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ``X0..X{dim_x-1}`` and/or ``Y0..Y{dim_y-1}``.

    Raises
    ------
    TypeError
        If ``x`` or ``y`` elements do not have a ``flatten`` method.
    ValueError
        If the flattened sizes do not match ``dim_x`` or ``dim_y``.
    """
    data = []
    for idx, x, y in listData:
        if __debug__ and (not hasattr(x, "flatten") or not hasattr(y, "flatten")):
            raise TypeError(f"Elements at index {idx} are not numpy arrays.")
        x_values = x.flatten()
        y_values = y.flatten()
        if __debug__ and (len(x_values) != dim_x or len(y_values) != dim_y):
            raise ValueError(
                f"Unexpected sizes at index {idx}: "
                f"X={len(x_values)} (expected {dim_x}), "
                f"Y={len(y_values)} (expected {dim_y})"
            )
        if withoutX:
            data.append([*y_values])
        else:
            data.append([*x_values, *y_values])

    columns = []
    if not withoutX:
        columns += [f"X{c}" for c in range(dim_x)]
    columns += [f"Y{c}" for c in range(dim_y)]

    return pd.DataFrame(data, columns=columns)


# ----------------------------------------------------------------------
# Robust file reader
# ----------------------------------------------------------------------
def _guess_encoding(raw: bytes) -> str:
    """UTF-8 if the bytes decode as such; otherwise chardet's guess if installed, else latin-1."""
    try:
        raw.decode("utf-8")
        return "utf-8"
    except UnicodeDecodeError as e:
        if e.start >= len(raw) - 3:  # only the sample's cut through a last character
            return "utf-8"
    try:
        import chardet  # optional: better guesses for legacy encodings
    except ImportError:
        return "latin-1"  # decodes any byte sequence
    return chardet.detect(raw)["encoding"] or "latin-1"


def read_unknown_file(
    filepath: str,
    nrows_detect: int = 500,
    verbose: int = 0,
    has_header: bool | None = None,
) -> pd.DataFrame:
    """
    Read a data file (CSV, TSV, Parquet, JSON, Excel) robustly.

    Automatically detects encoding, delimiter, and header presence for
    text-based formats. Parquet, JSON, and Excel files are read directly.

    Parameters
    ----------
    filepath : str
        Path to the file to read.
    nrows_detect : int, optional
        Number of rows used for delimiter/header sniffing (default ``500``).
    verbose : int, optional
        Verbosity level: ``0`` = silent, ``2`` = detailed (default ``0``).
    has_header : bool, optional
        Whether the first line of a text file holds the column names. Guessed
        from the first rows when ``None`` (default); empty cells can mislead the guess.

    Returns
    -------
    pd.DataFrame
        Loaded data.

    Raises
    ------
    ValueError
        If the file extension is not recognised.
    Exception
        Any I/O or parsing error is logged and re-raised.
    """
    if not isinstance(nrows_detect, int) or nrows_detect < 1:
        raise ValueError(f"nrows_detect must be an integer >= 1, got {nrows_detect!r}.")

    path = Path(filepath)
    # FIX: Path.suffix used instead of os.path.splitext (pathlib already imported)
    ext = path.suffix.lower()
    # FIX: bare try/except with raise removed (added nothing)
    with path.open("rb") as f:
        raw_data = f.read(50_000)
    encoding = _guess_encoding(raw_data)
    if ext == ".parquet":
        return pd.read_parquet(path)
    if ext == ".json":
        return pd.read_json(path, encoding=encoding)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext in (".csv", ".txt", ".dat", ".tsv", ""):
        with path.open(encoding=encoding) as f:
            sample_lines = [next(f, "") for _ in range(min(nrows_detect, 10))]
        sample = "".join(sample_lines)

        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t| ")
            sep = dialect.delimiter
            if has_header is None:
                has_header = csv.Sniffer().has_header(sample)
        except csv.Error:
            sep = ","
            has_header = has_header is not False

        return pd.read_csv(
            path, sep=sep, header=0 if has_header else None, encoding=encoding,
            float_precision="round_trip",
        )

    raise ValueError(f"Unrecognised file format: {ext}")


def name_analysis(listStr: list[str]) -> dict:
    """
    Analyse a list of column names and return dimension metadata.

    Columns are classified by their prefix: ``"True"`` for ground truth,
    ``"X"`` for state components, ``"Y"`` for observation components.

    Parameters
    ----------
    listStr : list of str
        Column names to analyse.

    Returns
    -------
    dict
        Dictionary with keys:

        - ``dim_x_true`` : int  — number of columns starting with ``"True"``
        - ``dim_x``      : int  — number of columns starting with ``"X"``
        - ``dim_y``      : int  — number of columns starting with ``"Y"``
        - ``correct``    : bool — ``True`` if all X columns precede all Y columns
        - ``others``     : list — columns not starting with ``"X"``, ``"Y"``, or ``"True"``

    Raises
    ------
    TypeError
        If ``listStr`` is not a list or tuple.
    """
    if not isinstance(listStr, (list, tuple)):
        raise TypeError("Input must be a list or tuple of strings.")

    dim_x_true = sum(s.startswith("True") for s in listStr)
    dim_x = sum(s.startswith("X") for s in listStr)
    dim_y = sum(s.startswith("Y") for s in listStr)
    others = [
        s
        for s in listStr
        if not (s.startswith("X") or s.startswith("Y") or s.startswith("True"))
    ]

    ok = True
    x_ended = False
    for s in listStr:
        if s.startswith("X"):
            if x_ended:
                ok = False
                break
        elif s.startswith("Y"):
            x_ended = True

    return {
        "dim_x_true": dim_x_true,
        "dim_x": dim_x,
        "dim_y": dim_y,
        "correct": ok,
        "others": others,
    }


# ----------------------------------------------------------------------
# File data generator
# ----------------------------------------------------------------------
def file_data_generator(
    filename: str,
    dim_x: int,
    dim_y: int,
    verbose: int = 0,
) -> Generator[tuple[int, np.ndarray | None, np.ndarray], None, None]:
    """
    Read a data file and yield ``(k, x, y)`` tuples one step at a time.

    If the file contains no X columns, ``x`` is ``None`` at every step.
    Row index ``k`` is a contiguous integer starting at ``0``, regardless
    of the original DataFrame index.

    Parameters
    ----------
    filename : str
        Path to the data file.
    dim_x : int
        Expected dimension of the state vector.
    dim_y : int
        Expected dimension of the observation vector.
    verbose : int, optional
        Verbosity level passed to :func:`read_unknown_file` (default ``0``).

    Yields
    ------
    k : int
        Contiguous time step index starting at ``0``.
    x : np.ndarray or None
        State vector at step ``k``, shape ``(dim_x, 1)``.
        ``None`` if the file contains no X columns.
    y : np.ndarray
        Observation vector at step ``k``, shape ``(dim_y, 1)``.

    Raises
    ------
    ValueError
        If ``dim_x`` or ``dim_y`` do not match the X / Y columns, or X has NaN.
    """
    # Columns are picked by name below, so the first line must hold the names.
    df = read_unknown_file(filename, verbose=verbose, has_header=True)
    # Columns are picked by name, never by position: a time or index column,
    # or Y written before X, used to shift every value into the wrong slot.
    x_cols = [c for c in df.columns if str(c).startswith("X")]
    y_cols = [c for c in df.columns if str(c).startswith("Y")]
    if x_cols and len(x_cols) != dim_x:
        raise ValueError(
            f"Incorrect X dimension: expected {dim_x}, found {len(x_cols)}.\n"
            f"Columns: {list(df.columns)}"
        )
    if len(y_cols) != dim_y:
        raise ValueError(
            f"Incorrect Y dimension: expected {dim_y}, found {len(y_cols)}.\n"
            f"Columns: {list(df.columns)}"
        )

    X = df[x_cols].to_numpy(dtype=float) if x_cols else None
    Y = df[y_cols].to_numpy(dtype=float)
    if X is not None and np.isnan(X).any():
        rows = np.flatnonzero(np.isnan(X).any(axis=1))[:5].tolist()
        raise ValueError(
            f"NaN in the true states X at rows {rows}: errors would be NaN. "
            "Remove the X columns to filter without ground truth."
        )

    for k in range(len(df)):
        yield k, (None if X is None else X[k][:, None]), Y[k][:, None]
