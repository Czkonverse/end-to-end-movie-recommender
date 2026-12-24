"""Exercise Day 4 using small examples that do not require the MovieLens files."""

import json

import pandas as pd
import pytest

from recsys.data.pipeline import check_reference, write_outputs
from recsys.data.preprocessing import build_history, prepare_ratings
from recsys.data.splitting import build_snapshot, temporal_split


@pytest.fixture
def events():
    return pd.DataFrame(
        [
            (1, 1, 4, 10),
            (1, 2, 1, 11),
            (2, 3, 3, 15),
            (1, 3, 5, 20),
            (2, 1, 4, 20),
            (3, 2, 5, 21),
            (3, 4, 5, 22),
            (4, 1, 2, 24),
            (4, 2, 5, 30),
            (2, 4, 4, 30),
        ],
        columns=["user_id", "movie_id", "rating", "timestamp"],
    )


@pytest.fixture
def movies():
    return pd.DataFrame(
        {
            "movie_id": [1, 2, 3, 4, 5],
            "title": ["First", "Second", "Third", "Fourth", "Fifth"],
            "genres": "Drama",
        }
    )


@pytest.fixture
def users():
    return pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4],
            "gender": "F",
            "age": 25,
            "occupation": 3,
            "zip_code": "02460",
        }
    )


@pytest.fixture
def split(events):
    return temporal_split(events, validation_start=20, test_start=30)


def test_clean_without_mutating_source(events, movies, users):
    raw = pd.concat([events.iloc[::-1], events.iloc[:1]], ignore_index=True)
    clean, audit = prepare_ratings(raw, movies, users, full_dataset=False)
    assert audit["exact_duplicates_removed"] == 1
    assert len(raw) == 11
    expected = events.iloc[[0, 1, 2, 3, 4, 5, 6, 7, 9, 8]].reset_index(drop=True)
    pd.testing.assert_frame_equal(clean, expected)


def test_conflicting_ratings_are_not_silently_merged(events, movies, users):
    raw = pd.concat([events, events.iloc[:1].assign(rating=2)], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate user-item"):
        prepare_ratings(raw, movies, users, full_dataset=False)


def test_ties_and_partition_coverage(events, split):
    assert split.train.timestamp.tolist() == [10, 11, 15]
    assert split.validation.timestamp.tolist() == [20, 20, 21, 22, 24]
    assert split.test.timestamp.tolist() == [30, 30]
    restored = pd.concat([split.train, split.validation, split.test], ignore_index=True)
    pd.testing.assert_frame_equal(restored, events)


@pytest.mark.parametrize(("start", "end"), [(20, 20), (30, 20), (1, 20), (20, 50), (16, 18)])
def test_invalid_or_empty_windows(events, start, end):
    with pytest.raises(ValueError):
        temporal_split(events, validation_start=start, test_start=end)


def test_unseen_catalog_items_and_user_groups(split, movies):
    snap = build_snapshot(split.train, split.validation, movies, threshold=4)
    assert snap.history.catalog.movie_id.tolist() == [1, 2, 3]
    assert snap.history.positives.movie_id.tolist() == [1]
    assert snap.history.seen.values.tolist() == [[1, 1], [1, 2], [2, 3]]
    assert snap.targets.values.tolist() == [[1, 3], [2, 1], [3, 2]]
    assert snap.outside_catalog_events == 1
    assert snap.cohorts.cohort.tolist() == [
        "positive_history",
        "no_positive_history",
        "new_user",
        "new_user",
    ]
    assert snap.cohorts.target_count.tolist() == [1, 1, 1, 0]


def test_seen_low_score_is_excluded_even_after_a_positive_rerating(split, movies):
    future = split.validation.copy()
    future.loc[0, "movie_id"] = 2
    snap = build_snapshot(split.train, future, movies, threshold=4)
    assert snap.previously_seen_events == 1
    assert snap.targets.user_id.tolist() == [2, 3]


def test_future_changes_cannot_affect_history(split, movies):
    a = build_snapshot(split.train, split.validation, movies, threshold=4)
    b = build_snapshot(split.train, split.validation.assign(rating=1), movies, threshold=4)
    assert not a.targets.empty and b.targets.empty
    for field in ("catalog", "seen", "positives"):
        pd.testing.assert_frame_equal(getattr(a.history, field), getattr(b.history, field))


def test_overlapping_inputs_fail(split, movies):
    with pytest.raises(ValueError, match="strictly precede"):
        build_snapshot(split.train, split.validation.assign(timestamp=15), movies, threshold=4)


def test_missing_metadata_fails(split, movies):
    with pytest.raises(ValueError, match="metadata"):
        build_history(split.train, movies.iloc[:2], threshold=4)


def test_final_snapshot_includes_validation_history(split, movies):
    past = pd.concat([split.train, split.validation], ignore_index=True)
    final = build_snapshot(past, split.test, movies, threshold=4)
    assert final.history.catalog.movie_id.tolist() == [1, 2, 3, 4]
    assert final.targets.values.tolist() == [[2, 4], [4, 2]]


def test_day3_regression_check():
    with pytest.raises(ValueError, match="train_rows"):
        check_reference({"train_rows": 2}, {"train_rows": 3})


def test_parquet_round_trip_and_repeat_run(tmp_path, split):
    for frame in (split.train, split.validation):
        write_outputs(tmp_path, {"history/sample.parquet": frame}, {"rows": len(frame)})
        actual = pd.read_parquet(tmp_path / "history/sample.parquet")
        pd.testing.assert_frame_equal(frame, actual)
        assert json.loads((tmp_path / "manifest.json").read_text())["rows"] == len(frame)


def test_pipeline_rejects_missing_timestamp(events):
    events.loc[0, "timestamp"] = None
    with pytest.raises(ValueError, match="timestamps"):
        temporal_split(events, validation_start=20, test_start=30)
