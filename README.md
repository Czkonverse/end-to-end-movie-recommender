# End-to-End Movie Recommender

How much does personalization improve on a list of popular movies? This project explores that question using [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/). The goal is to recommend 20 movies a user has never rated and measure how many they later rate four stars or higher.

**Status — Project setup complete.** The Python package, development environment, import test, and lint checks are in place. The next milestone is to load and validate the MovieLens data, then establish a popularity baseline.

## Recommendation tasks

| Scenario | Input | Planned output |
| --- | --- | --- |
| Personalized recommendations | A user's rating history | Retrieve up to 100 candidates and rank them to select 20 movies. |
| Similar movies | A single movie | Suggest 20 related titles, excluding the original movie. |
| Cold start | A user with no positive ratings | Recommend popular movies, excluding any titles the user has already rated. |

## Quick start

Install [Conda](https://docs.conda.io/projects/conda/en/stable/user-guide/install/index.html) and Git, then run the following commands.

```bash
git clone https://github.com/Czkonverse/end-to-end-movie-recommender.git
cd end-to-end-movie-recommender
conda env create -f environment.yml
conda activate movie-recsys
```

The environment uses Python 3.11 and installs the project in editable mode with its development dependencies, including JupyterLab, pytest, and Ruff.

Run the following checks from the repository root. The current test suite does not require a dataset.

```bash
python -m pytest -q
ruff check .
```

## Planned experiments

1. **Establish a baseline.** Rank movies by the number of distinct users who gave them at least four stars before the evaluation cutoff.
2. **Compare retrieval methods.** Evaluate ItemCF, DeepWalk embeddings, and genre similarity separately. Combine them with the popularity baseline and measure how many additional relevant movies each method retrieves.
3. **Evaluate ranking.** Compare logistic regression and DeepFM on the same candidate sets. Also measure end-to-end performance so that missed candidates count against the system.
4. **Serve and scale.** Expose recommendations through FastAPI, package the service with Docker, and measure latency and peak memory. Repeat the experiments on [MovieLens 25M](https://grouplens.org/datasets/movielens/25m/).

## Offline evaluation

The evaluation will use global time cutoffs for training, validation, and testing. Each recommendation will use only information available before its cutoff. Movies rated earlier will be excluded, regardless of the score.

| Stage | Metrics | Question |
| --- | --- | --- |
| Retrieval | Recall@100, HitRate@100 | How many future favorites reach the candidate set, and how many users get at least one hit? |
| Ranking | Precision@20, Recall@20, NDCG@20 | How many relevant movies make the final list, and how high do they rank? |
| Catalog coverage | Coverage@20 | What fraction of the eligible catalog appears in at least one recommendation list? |

MovieLens records when users submit ratings. It does not capture every movie they saw or when they watched it. These metrics measure how well recommendations anticipate future high ratings. An unrated movie may still be one the user would enjoy.

## Repository layout

| Path | Purpose |
| --- | --- |
| `configs/` | Experiment settings and model parameters |
| `data/` | Local datasets and processed tables |
| `docs/` | Design decisions and technical documentation |
| `notebooks/` | Exploratory data analysis and visualizations |
| `src/recsys/data/` | Data loading, validation, and temporal splits |
| `src/recsys/retrieval/` | Candidate retrieval methods |
| `src/recsys/evaluation/` | Offline metrics and evaluation workflows |
| `tests/` | Automated tests |
| `reports/` | Experiment summaries and figures |
| `runs/` | Local logs and experiment artifacts |

## Data and attribution

Download [MovieLens 1M from GroupLens](https://grouplens.org/datasets/movielens/1m/) and extract the archive under `data/raw/` so that the ratings file is at `data/raw/ml-1m/ratings.dat`. Keep datasets and run artifacts local. Git ignores the contents of `data/` and `runs/` except for the `.gitkeep` placeholders.

See the [MovieLens 1M documentation](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) for the file formats and terms of use.

F. Maxwell Harper and Joseph A. Konstan (2015). [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872). *ACM Transactions on Interactive Intelligent Systems*, 5(4), Article 19.
