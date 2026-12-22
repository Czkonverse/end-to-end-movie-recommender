"""Test the MovieLens 1M loader and validation rules with synthetic data."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd

from recsys.data.loader import load_movies, load_ratings, load_users
from recsys.data.validation import validate_ml1m


class TestMovieLensValidation(TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "ratings.dat").write_text(
            "1::2::5::978300760\n1::4::2::978300761\n", encoding="utf-8"
        )
        (root / "movies.dat").write_text(
            "2::Café (1998)::Comedy|Drama\n4::Storm (1997)::Action\n8::Dawn (1999)::Drama\n",
            encoding="latin-1",
        )
        (root / "users.dat").write_text(
            "1::F::18::10::02460\n2::M::25::12::10001\n", encoding="utf-8"
        )
        self.ratings = load_ratings(root / "ratings.dat")
        self.movies = load_movies(root / "movies.dat")
        self.users = load_users(root / "users.dat")

    def validate(self, *, full: bool = False) -> dict[str, int | str]:
        return validate_ml1m(self.ratings, self.movies, self.users, full_dataset=full)

    def test_loader_preserves_text_and_first_row(self) -> None:
        self.assertEqual(self.movies.at[0, "title"], "Café (1998)")
        self.assertEqual(self.users.at[0, "zip_code"], "02460")
        self.assertEqual(self.ratings["rating"].tolist(), [5.0, 2.0])

    def test_short_histories_and_unrated_movies_are_valid_in_a_subset(self) -> None:
        report = self.validate()
        self.assertEqual(report["unrated_movies"], 1)
        self.assertEqual(report["users_without_ratings"], 1)
        self.assertEqual(report["min_ratings_per_user"], 0)
        self.assertEqual(report["max_ratings_per_user"], 2)

    def test_full_release_counts_users_with_no_ratings(self) -> None:
        self.movies = pd.DataFrame(
            {"movie_id": range(1, 21), "title": "Example", "genres": "Drama"}
        )
        self.ratings = pd.DataFrame(
            {"user_id": 1, "movie_id": range(1, 21), "rating": 5, "timestamp": 978300760}
        )
        with self.assertRaisesRegex(ValueError, "fewer than 20"):
            self.validate(full=True)

    def test_duplicate_pair_with_different_scores_is_rejected(self) -> None:
        self.ratings.at[1, "movie_id"] = 2
        with self.assertRaisesRegex(ValueError, "Duplicate user-item"):
            self.validate()

    def test_missing_movie_reference(self) -> None:
        self.ratings.at[0, "movie_id"] = 7
        with self.assertRaisesRegex(ValueError, "ratings.movie_id"):
            self.validate()

    def test_missing_user_reference(self) -> None:
        self.ratings.at[0, "user_id"] = 3
        with self.assertRaisesRegex(ValueError, "ratings.user_id"):
            self.validate()

    def test_invalid_half_star_rating(self) -> None:
        self.ratings.at[0, "rating"] = 4.5
        with self.assertRaisesRegex(ValueError, "ratings.rating"):
            self.validate()

    def test_negative_or_future_timestamp(self) -> None:
        for value in (-1, 9_000_000_000):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "timestamp"):
                self.ratings.at[0, "timestamp"] = value
                self.validate()

    def test_invalid_genre_in_combination(self) -> None:
        self.movies.at[0, "genres"] = "Drama|Unknown"
        with self.assertRaisesRegex(ValueError, "movies.genres"):
            self.validate()

    def test_missing_column(self) -> None:
        self.users = self.users.drop(columns="age")
        with self.assertRaisesRegex(ValueError, "missing columns"):
            self.validate()

    def test_missing_title(self) -> None:
        self.movies.at[0, "title"] = pd.NA
        with self.assertRaisesRegex(ValueError, "Missing values"):
            self.validate()

    def test_duplicate_movie_id(self) -> None:
        self.movies.at[1, "movie_id"] = 2
        with self.assertRaisesRegex(ValueError, "Duplicate movies.movie_id"):
            self.validate()
