# Building a Book Recommender

This project builds a relational data pipeline and a reader dashboard for book recommendations. It uses Goodbooks-10k ratings and metadata, a Kaggle Goodreads metadata file, and the cleaned Hugging Face Goodreads catalog. The Flask dashboard is backed by the same SQLite database and Python prediction models described in the project analysis.

## Problem definition

Readers are overwhelmed by the number of books available online. Recommendation engines help them discover titles based on what similar readers enjoyed, metadata about the books, or a blend of both. The challenge is not only the model, but also the data management pipeline behind it: separate files need to be joined, cleaned, and loaded into a consistent schema so the recommendation models can run reliably.

## Project scope

This project covers the three required components from the course brief:

- Data science: analyzing user-item patterns and book features
- Machine learning: building different recommendation models
- Database: storing the data in a schema that supports querying, aggregation, and feature generation

## Recommendation strategies

1. Collaborative filtering
   - Recommends books based on similarity among readers
   - Learns from the user-item matrix built from ratings

2. Content-based filtering
   - Recommends books using features like author, genre, tags, and metadata
   - Helps when a user has limited rating history

3. Hybrid recommendation
   - Combines collaborative and content-based evidence
   - Designed to balance accuracy and cold-start performance

## Data pipeline design

The project uses SQLite as a reproducible local SQL database (the evaluation rubric permits SQLite). The schema includes:

- `books` and `users` dimension tables
- `ratings` interaction table with a 1–5 constraint and unique user/book key
- `rating_partitions` table with a fixed-seed train/test assignment and reproducible model sample
- `tags` and `book_tags` tables (the local checkout has tag names but not the book-to-tag mapping file)
- `external_book_metadata` preserving Kaggle/Hugging Face source rows and verified ISBN matches
- SQL views and example analysis queries for rating summaries, coverage, and popularity

The generated database is local and can be rebuilt from the source files with the provided loader. Raw CSVs and Parquet files are not overwritten.

## Tech stack

- Python 3.12
- Flask
- SQLite (default local database)
- SQL for data modeling and feature preparation
- scikit-learn for recommendation logic and similarity scoring
- Pandas and NumPy for light ETL and data analysis

## Project structure

- `book_recommender/` – application and recommendation logic
- `data/` – sample book, rating, and tag datasets
- `data/goodreads_books_clean_part-*.parquet` – cleaned Goodreads metadata catalog split into two Parquet files
- `data/processed/` – cleaned Goodbooks and Kaggle metadata CSVs
- `sql/schema.sql` and `sql/analysis_queries.sql` – relational schema, views, indexes, and example queries
- `scripts/clean_datasets.py` – reproducible cleaning for Goodbooks and Kaggle CSVs
- `scripts/load_database.py` – load the cleaned sources and ratings into SQLite
- `scripts/exploratory_analysis.py` – run SQL-based EDA and create three report figures
- `scripts/train_models.py` – train Linear Regression and Random Forest, compare against a mean baseline, and measure top-10 recommendations
- `reports/goodreads_cleaning_report.md` – Hugging Face row counts and cleaning notes
- `reports/data_cleaning_report.md` – missing-value, validation, and transformation report
- `reports/exploratory_analysis.md` – summary statistics, insights, and EDA figures
- `reports/model_evaluation.md` – generated metrics and figures after training
- `reports/project_progress_report.md` – current progress, methods, risks, and remaining work
- `reports/final_report_draft.md` – editable final-report draft to fact-check and rewrite as a team
- `reports/contribution_statement.md` – contribution statement draft for both teammates to verify
- `scripts/clean_goodreads.py` – rerunnable Hugging Face metadata cleaning pipeline
- `templates/` – dashboard UI
- `static/` – styling and browser logic
- `tests/` – validation checks
- `run.py` – app entry point

## Local setup

Use Python 3.10 or newer. From this folder, create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

The Flask dashboard reads the same SQLite database and saved Linear Regression and Random Forest models used by the analysis pipeline. It can show popularity and predicted-rating picks for a selected reader alongside the held-out model comparison.

## Data preparation and evaluation

The primary prediction target is the user’s 1–5 `rating` in `data/ratings.csv`; user ID and book ID identify each observation. Book-level `average_rating` is an aggregate and is excluded from model predictors to avoid target leakage. The models use training-only user/book rating summaries and book metadata; missing numeric/categorical model inputs are imputed inside the scikit-learn training pipelines.

From the project folder, install dependencies and build the cleaned files, relational database, and model results:

```bash
python3 -m pip install -r requirements.txt
python3 scripts/clean_datasets.py
python3 scripts/clean_goodreads.py
python3 scripts/load_database.py --rebuild
python3 scripts/exploratory_analysis.py
python3 scripts/train_models.py
python3 run.py
```

Open `http://127.0.0.1:5000` after the scripts finish. The cleaner writes outputs under `data/processed/` and records all transformations in `reports/data_cleaning_report.md`. The SQL database is saved as `data/recommender.sqlite` and is ignored by Git; rerun the loader to recreate it. `scripts/train_models.py` saves model files under `models/` for the dashboard; those files are also local and are rebuilt by the training command. Evaluation reports and figures are generated under `reports/`.

The ratings data has 5,976,479 user-book observations, 53,424 users, and 10,000 books. The Kaggle source contains 11,127 metadata rows; the cleaned Hugging Face catalog contains 499,840 rows. The current local checkout includes Goodbooks `tags.csv` but not the related `book_tags.csv` or `to_read.csv`; the project records those gaps and does not invent associations.


## Course submission items for the team

- Review and rewrite the final report draft in your own words, check all results, and cite sources and tools as required by the course guidelines.
- Record the required 5–8 minute group video with both members explaining the question, sources, database, methods, results, limitations, and each person's contribution.
- Confirm the contribution statement with both teammates before submitting.
- The original proposal described PostgreSQL and five recommendation approaches. This implementation uses SQLite (allowed by the rubric), the requested Linear Regression and Random Forest rating models, and mean-rating and popularity baselines. Explain this scope change in the final report.
- The local checkout does not include `book_tags.csv` or `to_read.csv`; the upstream Goodbooks repository lists these files, so they can be added if time allows.

## Notes

This implementation follows the proposal’s spirit: focus on data management, relational design, and a comparison of recommendation strategies rather than relying on a single opaque model.
