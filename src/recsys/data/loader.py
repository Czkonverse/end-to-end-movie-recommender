"""Load raw MovieLens 1M tables without filtering or aggregating rows."""

from pathlib import Path

import pandas as pd


def _read_ml1m(
    file_path: str | Path,
    dtypes: dict[str, str],
    *,
    encoding: str = "utf-8",
) -> pd.DataFrame:
    """Read a headerless, double-colon-delimited file in schema order.

    Args:
        file_path: Path to one of the .dat tables in MovieLens 1M.
        dtypes: Ordered mapping of column name to pandas dtype. The key order
            defines the column order in the raw file.
        encoding: Text encoding of the file. ``movies.dat`` requires
            ``"latin-1"`` because it contains non-UTF-8 characters.

    Returns:
        A DataFrame with the columns named and typed as in ``dtypes``.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        IsADirectoryError: If the specified path is a directory.
    """
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.is_dir():
        raise IsADirectoryError(f"Expected a file, but received a directory: {path}")

    return pd.read_csv(
        path,
        sep="::",
        engine="python",
        header=None,
        names=list(dtypes),
        dtype=dtypes,
        encoding=encoding,
        keep_default_na=False,
        na_values=[""],
    )


def load_ratings(file_path: str | Path) -> pd.DataFrame:
    """Load ratings.dat, preserving the original Unix timestamps in seconds.

    Args:
        file_path: Path to the ratings.dat file.

    Returns:
        A DataFrame with user_id, movie_id, rating and timestamp columns.
    """
    dtypes = {
        "user_id": "int32",
        "movie_id": "int32",
        "rating": "float32",
        "timestamp": "int64",
    }

    return _read_ml1m(file_path, dtypes)


def load_movies(file_path: str | Path) -> pd.DataFrame:
    """Load movies.dat, keeping titles and pipe-separated genres intact.

    ``movies.dat`` is latin-1 encoded, so it must not be read as UTF-8.

    Args:
        file_path: Path to the movies.dat file.

    Returns:
        A DataFrame with movie_id, title and genres columns. ``genres`` is a
        ``"|"``-separated string and is intentionally left unsplit.
    """
    dtypes = {
        "movie_id": "int32",
        "title": "string",
        "genres": "string",
    }

    return _read_ml1m(file_path, dtypes, encoding="latin-1")


def load_users(file_path: str | Path) -> pd.DataFrame:
    """Load users.dat, preserving age group codes and leading zeros in ZIP codes.

    ``zip_code`` is read as a string so that leading zeros (e.g. ``02138``)
    are not lost.

    Args:
        file_path: Path to the users.dat file.

    Returns:
        A DataFrame with user_id, gender, age, occupation and zip_code columns.
    """
    dtypes = {
        "user_id": "int32",
        "gender": "string",
        "age": "int16",
        "occupation": "int16",
        "zip_code": "string",
    }

    return _read_ml1m(file_path, dtypes)
