# Building a Book Recommender

This project is a working implementation of the proposal titled “Building a Book Recommender.” It follows the same core idea: build a relational data pipeline around the `goodbooks-10k` dataset, then compare collaborative filtering, content-based recommendation, and a hybrid approach.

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

The pipeline follows the proposal’s database-focused structure:

- `books` table: metadata such as title, author, and genre
- `ratings` table: user-book-rating records
- `tags` table: descriptive tags attached to books
- SQL queries generate the user-item matrix and feature vectors
- Recommendation logic runs on top of the normalized relational data model

The project is organized to be PostgreSQL-ready while remaining easy to run locally with SQLite for coursework demos.

## Tech stack

- Python 3.12
- Flask
- SQLite (default local database)
- PostgreSQL-ready pipeline design
- SQL for data modeling and feature preparation
- scikit-learn for recommendation logic and similarity scoring
- Pandas and NumPy for light ETL and data analysis

## Project structure

- `book_recommender/` – application and recommendation logic
- `data/` – sample book, rating, and tag datasets
- `data/goodreads_books_clean_part-*.parquet` – cleaned Goodreads metadata catalog split into two Parquet files
- `reports/goodreads_cleaning_report.md` – row counts and field-by-field cleaning notes
- `scripts/clean_goodreads.py` – rerunnable source download and cleaning pipeline
- `templates/` – dashboard UI
- `static/` – styling and browser logic
- `tests/` – validation checks
- `run.py` – app entry point

## Local setup

```bash
cd /Users/nikithapm/Downloads/bookRecommendation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 run.py
```

Then open:

```text
http://127.0.0.1:5000
```

## Dataset and evaluation

The app continues to use the compact `data/books.csv`, `data/ratings.csv`, and `data/tags.csv` sample files. A separate cleaned Goodreads metadata catalog is available for content-based features and ISBN matching; its provenance and full cleaning decisions are documented in `reports/goodreads_cleaning_report.md`. The dataset contains 500,000 Goodreads book records and is sourced from [pfaha/goodreads-books on Hugging Face](https://huggingface.co/datasets/pfaha/goodreads-books).

To rebuild the catalog and report, install the project requirements and run:

```bash
python3 scripts/clean_goodreads.py
```

The output is two compressed Parquet files. Read both and concatenate their rows to load the complete catalog. They are separate from the app's current sample inputs so adding the larger catalog does not change existing demo behavior.

## Notes

This implementation follows the proposal’s spirit: focus on data management, relational design, and a comparison of recommendation strategies rather than relying on a single opaque model.
