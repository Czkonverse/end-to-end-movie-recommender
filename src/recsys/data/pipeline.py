"""Create the MovieLens 1M splits and the development snapshot from the project root."""

import argparse
import hashlib
import json
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow
import pyarrow.parquet as pq

from recsys.data.loader import load_movies, load_ratings, load_users
from recsys.data.preprocessing import prepare_ratings
from recsys.data.splitting import Snapshot, Split, build_snapshot, temporal_split


def summarize(split: Split, snapshot: Snapshot) -> dict[str, int]:
    """Count evaluated users separately from all users active in validation."""
    cohorts = snapshot.cohorts
    eligible = cohorts.loc[cohorts["target_count"] > 0, "cohort"]
    return {
        "train_rows": len(split.train),
        "validation_rows": len(split.validation),
        "test_rows": len(split.test),
        "train_users": int(split.train["user_id"].nunique()),
        "catalog_movies": len(snapshot.history.catalog),
        "positive_history_rows": len(snapshot.history.positives),
        "validation_users": len(cohorts),
        "personalized_users": int(eligible.eq("positive_history").sum()),
        "no_positive_history_users": int(eligible.eq("no_positive_history").sum()),
        "new_users": int(eligible.eq("new_user").sum()),
        "no_target_users": len(cohorts) - len(eligible),
        "outside_catalog_events": snapshot.outside_catalog_events,
        "previously_seen_events": snapshot.previously_seen_events,
        "target_pairs": len(snapshot.targets),
    }


def check_reference(actual: dict[str, int], expected: dict[str, int]) -> None:
    """Fail before writing files if an EDA reference count changed."""
    if not expected:
        raise ValueError("No EDA reference values found")
    errors = [
        f"{key}: expected {value}, got {actual.get(key)}"
        for key, value in expected.items()
        if actual.get(key) != value
    ]
    if errors:
        raise ValueError("EDA mismatch\n" + "\n".join(errors))


def write_outputs(output: Path, tables: dict[str, pd.DataFrame], manifest: dict) -> None:
    """Stage all tables, check Parquet metadata and publish the manifest last."""
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        staging = Path(temp)
        for name, table in tables.items():
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(path, engine="pyarrow", index=False, compression="snappy")
            if pq.read_metadata(path).num_rows != len(table):
                raise OSError(f"Incomplete Parquet file: {name}")
        marker = "manifest.json"
        (staging / marker).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        (output / marker).unlink(missing_ok=True)
        for name in [*tables, marker]:
            dest = output / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(dest)


def run(config_path: Path, *, check_eda: bool = False) -> dict:
    """Process the full release. Do not construct test labels during development."""
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    raw, output = Path(cfg["raw_dir"]), Path(cfg["output_dir"])
    start, end = cfg["validation_start"], cfg["test_start"]
    threshold = cfg["positive_threshold"]
    movies = load_movies(raw / "movies.dat")
    events, audit = prepare_ratings(
        load_ratings(raw / "ratings.dat"),
        movies,
        load_users(raw / "users.dat"),
        full_dataset=True,
    )
    split = temporal_split(events, validation_start=start, test_start=end)
    snapshot = build_snapshot(split.train, split.validation, movies, threshold=threshold)
    counts = summarize(split, snapshot)
    if check_eda:
        check_reference(counts, cfg["reference"])

    tables = {
        "movies.parquet": movies,
        "train.parquet": split.train,
        "validation.parquet": split.validation,
        "holdout/test.parquet": split.test,
        "history/catalog.parquet": snapshot.history.catalog,
        "history/seen.parquet": snapshot.history.seen,
        "history/positives.parquet": snapshot.history.positives,
        "evaluation/targets.parquet": snapshot.targets,
        "evaluation/cohorts.parquet": snapshot.cohorts,
    }
    hashes = {}
    for name in ("ratings.dat", "movies.dat", "users.dat"):
        with (raw / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    manifest = {
        "dataset": "ml-1m",
        "source_sha256": hashes,
        "versions": {"pandas": pd.__version__, "pyarrow": pyarrow.__version__},
        "audit": audit,
        "positive_threshold": threshold,
        "validation_start": start,
        "test_start": end,
        "validation_start_utc": datetime.fromtimestamp(start, UTC).isoformat(),
        "test_start_utc": datetime.fromtimestamp(end, UTC).isoformat(),
        "eda_checked": check_eda,
        "counts": counts,
        "rows_by_file": {name: len(frame) for name, frame in tables.items()},
    }
    write_outputs(output, tables, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/ml-1m.toml"))
    parser.add_argument("--check-eda", action="store_true", help="Verify Day 3 reference counts")
    args = parser.parse_args()
    report = run(args.config, check_eda=args.check_eda)
    print(json.dumps(report["counts"], indent=2))
    if args.check_eda:
        print("Day 3 EDA checks passed.")


if __name__ == "__main__":
    main()
