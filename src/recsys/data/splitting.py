"""Split by global time and separate validation labels from model inputs."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from recsys.data.preprocessing import PAIR, History, build_history


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def temporal_split(events: pd.DataFrame, *, validation_start: int, test_start: int) -> Split:
    """Assign the entire cutoff second to the later window."""
    ts = events["timestamp"]
    if not validation_start < test_start:
        raise ValueError("validation_start must precede test_start")
    if ts.isna().any() or not pd.api.types.is_integer_dtype(ts):
        raise ValueError("Expected non-null timestamps in integer Unix seconds")
    masks = (ts < validation_start, (ts >= validation_start) & (ts < test_start), ts >= test_start)
    parts = [events.loc[mask].reset_index(drop=True) for mask in masks]
    if any(frame.empty for frame in parts):
        raise ValueError("Each split must contain at least one event")
    if sum(map(len, parts)) != len(events):
        raise ValueError("Split row counts do not match input")
    return Split(*parts)


@dataclass(frozen=True)
class Snapshot:
    history: History
    targets: pd.DataFrame
    cohorts: pd.DataFrame
    outside_catalog_events: int
    previously_seen_events: int


def build_snapshot(
    past: pd.DataFrame, future: pd.DataFrame, movies: pd.DataFrame, *, threshold: float
) -> Snapshot:
    """Use the past for recommendation inputs and the future only for evaluation."""
    if past.empty or future.empty or past["timestamp"].max() >= future["timestamp"].min():
        raise ValueError("History must strictly precede the target window")
    history = build_history(past, movies, threshold=threshold)
    high = future.loc[future["rating"] >= threshold, PAIR]
    available = high.loc[high["movie_id"].isin(history.catalog["movie_id"])]
    seen = pd.MultiIndex.from_frame(history.seen)
    repeated = pd.MultiIndex.from_frame(available).isin(seen)
    targets = available.loc[~repeated].drop_duplicates().sort_values(PAIR, ignore_index=True)

    # One row per active validation user, including users without eligible labels.
    ids = future["user_id"].drop_duplicates().sort_values(ignore_index=True)
    groups = np.select(
        [ids.isin(history.positives["user_id"]), ids.isin(history.seen["user_id"])],
        ["positive_history", "no_positive_history"],
        default="new_user",
    )
    target_counts = targets.groupby("user_id").size()
    cohorts = pd.DataFrame(
        {
            "user_id": ids,
            "cohort": groups,
            "target_count": ids.map(target_counts).fillna(0).astype("int32"),
        }
    )
    return Snapshot(history, targets, cohorts, len(high) - len(available), int(repeated.sum()))
