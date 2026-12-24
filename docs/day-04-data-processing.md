# MovieLens 1M data preparation

This pipeline reproduces the Day 3 chronological split and builds a single validation snapshot. Run it from the repository root after installing the editable package with its development dependencies. The Day 2 loader and validator must be present.

## Run and verify

Place the original `ratings.dat`, `movies.dat` and `users.dat` under `data/raw/ml-1m/`. Keep the raw files unchanged.

```bash
python -m pytest -q
ruff check src/recsys/data/preprocessing.py src/recsys/data/splitting.py src/recsys/data/pipeline.py tests/test_day4.py
python -m recsys.data.pipeline --check-eda
```

The default configuration is `configs/ml-1m.toml`. With `--check-eda`, a reference mismatch stops the run before publication. A successful run refreshes the named output files and writes the manifest last. Run one writer at a time and consume outputs only after a successful exit. Use a separate output directory for alternative experiments.

Data source: [GroupLens MovieLens 1M](https://grouplens.org/datasets/movielens/1m/). The reference archive SHA-256 is `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`. The manifest records hashes of the actual three input files. Keep raw and processed records local.

F. Maxwell Harper and Joseph A. Konstan (2015). [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).

## Data contract

The pipeline counts and removes identical rows, then validates the full release. Conflicting ratings for one user–movie pair stop the run for investigation. Original IDs and Unix seconds are retained. Events sort by timestamp, user ID and movie ID. Secondary keys make ties repeatable without inferring an order of viewing.

Cutoffs are fixed to the timestamps observed in the Day 3 notebook. Equal timestamps stay together. The validation interval starts at 2000-12-02 14:52:18 UTC (inclusive) and ends at 2000-12-29 23:43:34 UTC (exclusive).

| Under `data/processed/ml-1m/` | Rows | Meaning |
| --- | ---: | --- |
| `train.parquet` | 800,164 | All events before validation |
| `validation.parquet` | 100,024 | Events in the validation interval |
| `holdout/test.parquet` | 100,021 | Reserved for final evaluation |
| `movies.parquet` | 3,883 | All validated movie metadata |
| `history/catalog.parquet` | 3,662 | Movie metadata for items with any training rating |
| `history/seen.parquet` | 800,164 | Unique user–movie pairs at all rating levels |
| `history/positives.parquet` | 463,017 | Training events rated at least four stars |
| `evaluation/targets.parquet` | 57,807 | Eligible validation user–movie pairs |
| `evaluation/cohorts.parquet` | 1,134 | One row per active validation user and their target count |
| `manifest.json` | — | Input hashes, versions, cutoffs, audit and output counts |

The three event files partition the cleaned ratings. Users' demographic attributes are validated but are unnecessary for this benchmark. No ranking negatives, recency weights or history caps are applied here.

## Model and evaluator inputs

The recommender uses only the training window and the history tables. Exclude all previously rated movies even when the rating was low or neutral. The complete movie table includes unseen items, so use the history catalog for candidate generation. Availability is approximated by a prior observed rating.

Only the evaluator reads targets and cohorts. A target requires a validation rating of at least four stars, catalog membership and no prior rating by that user. Five high-rating events were outside the catalog. No target overlapped a previously seen pair.

| Cohort | Active users | Users with targets | Target pairs |
| --- | ---: | ---: | ---: |
| `positive_history` | 523 | 492 | 12,652 |
| `no_positive_history` | 0 | 0 | 0 |
| `new_user` | 611 | 611 | 45,155 |
| Total | 1,134 | 1,103 | 57,807 |

The 31 users with no target remain in the audit. Exclude them from target-dependent metrics. For Day 5, compute Recall@K per eligible user and average within each cohort. The median target count is 7 for personalized users and 46 for new users. Pooling all target pairs would give more influence to users with long target lists.

### Inspect one validation example locally

This example reconstructs a user's eligible catalog and exclusions without reading the test window. Keep its row-level data out of shared reports.

```python
from pathlib import Path

import pandas as pd

base = Path("data/processed/ml-1m")
cohorts = pd.read_parquet(base / "evaluation/cohorts.parquet")
eligible = cohorts.query("cohort == 'positive_history' and target_count > 0")
uid = eligible.iloc[0]["user_id"]
catalog = set(pd.read_parquet(base / "history/catalog.parquet")["movie_id"])
history = pd.read_parquet(base / "train.parquet").query("user_id == @uid")
seen = set(history["movie_id"])
seeds = set(history.loc[history["rating"] >= 4, "movie_id"])
targets = pd.read_parquet(base / "evaluation/targets.parquet").query("user_id == @uid")
assert seeds <= seen
assert set(targets["movie_id"]) <= catalog - seen
print(len(seen), len(seeds), len(catalog - seen), len(targets))
```

## Held-out evaluation

Do not use the holdout for model selection. After freezing the model and evaluation protocol, combine training and validation events as history and call `build_snapshot` with that history and the test window. Rebuild the catalog, seen pairs, user groups and all learned features at the later cutoff. Validation spans about 27 days and the test period about 791 days. Interpret their metrics in light of those different horizons.
