"""Prepare MovieLens 1M events and reusable point-in-time history tables."""

from dataclasses import dataclass

import pandas as pd

from recsys.data.validation import validate_ml1m

PAIR = ["user_id", "movie_id"]


def prepare_ratings(
    ratings: pd.DataFrame,
    movies: pd.DataFrame,
    users: pd.DataFrame,
    *,
    full_dataset: bool,
) -> tuple[pd.DataFrame, dict[str, int | str]]:
    """Count exact copies, reject conflicting pairs and retain every rating level."""
    clean = ratings.drop_duplicates(ignore_index=True)
    audit = validate_ml1m(clean, movies, users, full_dataset=full_dataset)
    audit["raw_rows"] = len(ratings)
    audit["exact_duplicates_removed"] = len(ratings) - len(clean)
    # IDs break ties for reproducibility only. They do not imply viewing order.
    clean = clean.sort_values(["timestamp", *PAIR], ignore_index=True)
    return clean, audit


@dataclass(frozen=True)
class History:
    """Model inputs built exclusively from events before the prediction time."""

    catalog: pd.DataFrame
    seen: pd.DataFrame
    positives: pd.DataFrame


def build_history(events: pd.DataFrame, movies: pd.DataFrame, *, threshold: float) -> History:
    """Build the available catalog, seen pairs and untruncated high ratings."""
    if events.empty or not 1 <= threshold <= 5:
        raise ValueError("Expected nonempty history and a threshold between 1 and 5")
    catalog = movies.loc[movies["movie_id"].isin(events["movie_id"])]
    if not catalog["movie_id"].is_unique or len(catalog) != events["movie_id"].nunique():
        raise ValueError("Each historical movie needs exactly one metadata row")
    if events.duplicated(PAIR).any():
        raise ValueError("Resolve repeated user-movie pairs before building history")
    return History(
        catalog=catalog.sort_values("movie_id", ignore_index=True),
        seen=events[PAIR].reset_index(drop=True),
        positives=events.loc[events["rating"] >= threshold].reset_index(drop=True),
    )
