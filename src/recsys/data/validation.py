"""Validate MovieLens 1M tables without changing the input data."""

import pandas as pd

_REQUIRED = {
    "ratings": ("user_id", "movie_id", "rating", "timestamp"),
    "movies": ("movie_id", "title", "genres"),
    "users": ("user_id", "gender", "age", "occupation", "zip_code"),
}
_FULL_COUNTS = {"ratings": 1_000_209, "movies": 3_883, "users": 6_040}
_GENRES = {
    "Action", "Adventure", "Animation", "Children's", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
    "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
}


def _check_table(name: str, frame: pd.DataFrame) -> None:
    """Check the loader output before selecting or joining columns."""
    if frame.empty:
        raise ValueError(f"{name} is empty")
    if not frame.columns.is_unique:
        raise ValueError(f"{name} has duplicate column names")
    missing = set(_REQUIRED[name]) - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")
    for col in _REQUIRED[name]:
        if frame[col].isna().any():
            raise ValueError(f"Missing values in {name}.{col}")


def _require(valid: pd.Series, field: str) -> None:
    """Report how many records failed a validation rule."""
    violations = int((~valid.fillna(False)).sum())
    if violations:
        raise ValueError(f"{field}: {violations} invalid record(s)")


def validate_ml1m(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    users: pd.DataFrame,
    *,
    full_dataset: bool,
) -> dict[str, int | str]:
    """Validate raw MovieLens 1M data and return a JSON-compatible summary.

    Set full_dataset=True only for the complete release. For a nonempty
    subset, pass False and supply metadata covering all referenced IDs.
    The report counts activity across the supplied user and movie tables.
    This function never filters, deduplicates, or edits the input tables.

    Raises:
        ValueError: If a table fails a validation rule.
    """
    tables = {"ratings": ratings, "movies": movies, "users": users}
    for name, frame in tables.items():
        _check_table(name, frame)

    for name, key, limit in (("users", "user_id", 6040), ("movies", "movie_id", 3952)):
        ids = tables[name][key]
        if not ids.is_unique:
            raise ValueError(f"Duplicate {name}.{key}")
        _require(ids.isin(range(1, limit + 1)), f"{name}.{key}")

    _require(users["gender"].isin(["F", "M"]), "users.gender")
    _require(users["age"].isin([1, 18, 25, 35, 45, 50, 56]), "users.age")
    _require(users["occupation"].isin(range(21)), "users.occupation")
    _require(users["zip_code"].str.strip().ne(""), "users.zip_code")
    _require(movies["title"].str.strip().ne(""), "movies.title")
    genres = movies["genres"].str.split("|", regex=False).explode()
    _require(genres.isin(_GENRES), "movies.genres")

    _require(ratings["user_id"].isin(users["user_id"]), "ratings.user_id")
    _require(ratings["movie_id"].isin(movies["movie_id"]), "ratings.movie_id")
    _require(ratings["rating"].isin([1, 2, 3, 4, 5]), "ratings.rating")
    if ratings.duplicated(["user_id", "movie_id"]).any():
        raise ValueError("Duplicate user-item pair in ratings")

    seconds = ratings["timestamp"]
    if not pd.api.types.is_integer_dtype(seconds):
        raise ValueError("ratings.timestamp must contain integer Unix seconds")
    dates = pd.to_datetime(seconds, unit="s", utc=True, errors="coerce")
    valid_time = dates.notna() & seconds.gt(0) & dates.le(pd.Timestamp.now(tz="UTC"))
    _require(valid_time, "ratings.timestamp")

    # Include users with zero ratings when checking minimum activity.
    counts = ratings.groupby("user_id").size().reindex(users["user_id"], fill_value=0)
    if full_dataset:
        _require(counts.ge(20), "users with fewer than 20 ratings")
        for name, expected in _FULL_COUNTS.items():
            actual = len(tables[name])
            if actual != expected:
                raise ValueError(f"{name}: expected {expected:,} rows, found {actual:,}")

    # Unrated titles are a catalog statistic, not an integrity error.
    return {
        "scope": "full" if full_dataset else "subset",
        "ratings": len(ratings),
        "movies": len(movies),
        "users": len(users),
        "unrated_movies": len(movies) - int(ratings["movie_id"].nunique()),
        "users_without_ratings": int(counts.eq(0).sum()),
        "min_ratings_per_user": int(counts.min()),
        "max_ratings_per_user": int(counts.max()),
        "first_rating_utc": dates.min().isoformat(),
        "last_rating_utc": dates.max().isoformat(),
    }
