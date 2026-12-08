#!/usr/bin/env python3
"""Load cleaned project datasets into the relational SQLite database."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import zlib
from collections import Counter
from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
SCHEMA = ROOT / "sql" / "schema.sql"
DEFAULT_DB = DATA / "recommender.sqlite"
SEED = 210
RATING_BATCH = 20_000
METADATA_BATCH = 5_000


def connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 30000")
    conn.executescript(SCHEMA.read_text(encoding="utf-8"))
    return conn


def as_int(value):
    if value is None or str(value).strip() == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def as_float(value):
    if value is None or str(value).strip() == "":
        return None
    try:
        result = float(value)
        return result if 0 <= result <= 5 else None
    except (TypeError, ValueError):
        return None


def deterministic_bucket(user_id, book_id):
    return zlib.crc32(f"{SEED}:{user_id}:{book_id}".encode("ascii")) % 100


def deterministic_model_sample(user_id, book_id):
    return int(zlib.crc32(f"sample:{SEED}:{user_id}:{book_id}".encode("ascii")) % 100 < 3)


def load_books(conn):
    path = PROCESSED / "goodbooks_clean.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        batch = []
        for row in rows:
            batch.append((
                as_int(row.get("book_id")), as_int(row.get("goodreads_book_id")),
                as_int(row.get("best_book_id")), as_int(row.get("work_id")),
                row.get("title") or "Unknown title", row.get("original_title"),
                row.get("authors") or "Unknown author", as_int(row.get("original_publication_year")),
                row.get("language_code"), row.get("isbn"), row.get("isbn13"),
                as_float(row.get("average_rating")), as_int(row.get("ratings_count")),
                as_int(row.get("books_count")), as_int(row.get("work_ratings_count")),
                as_int(row.get("work_text_reviews_count")),
            ))
    conn.executemany(
        """INSERT OR REPLACE INTO books
        (book_id,goodreads_book_id,best_book_id,work_id,title,original_title,authors,
         publication_year,language_code,isbn10,isbn13,average_rating,ratings_count,
         books_count,work_ratings_count,work_text_reviews_count)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", batch,
    )
    conn.commit()
    return len(batch)


def load_users_and_ratings(conn):
    ratings_file = DATA / "ratings.csv"
    users = set()
    with ratings_file.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            user_id = as_int(row.get("user_id"))
            if user_id is not None:
                users.add(user_id)
    conn.executemany("INSERT OR IGNORE INTO users(user_id) VALUES (?)", ((u,) for u in users))
    conn.commit()

    counts = Counter()
    batch_ratings, batch_splits = [], []
    with ratings_file.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        for row_number, row in enumerate(reader, start=1):
            user_id = as_int(row.get("user_id"))
            book_id = as_int(row.get("book_id"))
            rating = as_int(row.get("rating"))
            if user_id is None or book_id is None or rating is None or not 1 <= rating <= 5:
                counts["invalid_rating_rows"] += 1
                continue
            bucket = deterministic_bucket(user_id, book_id)
            split = "test" if bucket < 20 else "train"
            model_sample = deterministic_model_sample(user_id, book_id)
            batch_ratings.append((user_id, book_id, rating))
            batch_splits.append((user_id, book_id, split, model_sample))
            counts["input_rating_rows"] += 1
            counts[f"{split}_rows"] += 1
            counts["model_sample_rows"] += model_sample
            if len(batch_ratings) >= RATING_BATCH:
                counts["duplicate_rating_rows"] += insert_rating_batch(conn, batch_ratings, batch_splits)
                batch_ratings.clear()
                batch_splits.clear()
        if batch_ratings:
            counts["duplicate_rating_rows"] += insert_rating_batch(conn, batch_ratings, batch_splits)
    return counts


def insert_rating_batch(conn, ratings, splits):
    before = conn.total_changes
    conn.executemany("INSERT OR IGNORE INTO ratings(user_id,book_id,rating) VALUES (?,?,?)", ratings)
    conn.executemany(
        "INSERT OR REPLACE INTO rating_partitions(user_id,book_id,split,model_sample) VALUES (?,?,?,?)",
        splits,
    )
    return len(ratings) - (conn.total_changes - before - len(splits))


def load_tags(conn):
    path = DATA / "tags.csv"
    batch = []
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            tag_id, name = as_int(row.get("tag_id")), (row.get("tag_name") or "").strip()
            if tag_id is not None and name:
                batch.append((tag_id, name))
    conn.executemany("INSERT OR REPLACE INTO tags(tag_id,tag_name) VALUES (?,?)", batch)
    conn.commit()
    return len(batch)


def build_isbn_map(conn):
    mapping = {}
    for book_id, isbn10, isbn13 in conn.execute("SELECT book_id,isbn10,isbn13 FROM books"):
        if isbn10:
            mapping.setdefault(("10", isbn10), book_id)
        if isbn13:
            mapping.setdefault(("13", isbn13), book_id)
    return mapping


def match_book(isbn10, isbn13, isbn_map):
    if isbn13 and ("13", isbn13) in isbn_map:
        return isbn_map[("13", isbn13)]
    if isbn10 and ("10", isbn10) in isbn_map:
        return isbn_map[("10", isbn10)]
    return None


def insert_external_batch(conn, rows):
    if not rows:
        return
    conn.executemany(
        """INSERT OR REPLACE INTO external_book_metadata
        (source_name,source_record_id,matched_book_id,title,authors,isbn10,isbn13,
         description,genres_json,language_code,publication_year,publication_date,
         page_count,publisher,average_rating,ratings_count)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", rows,
    )
    conn.commit()


def load_kaggle_metadata(conn, isbn_map):
    path = PROCESSED / "goodreads2_clean.csv"
    batch, stats = [], Counter()
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            isbn10, isbn13 = row.get("isbn"), row.get("isbn13")
            matched = match_book(isbn10, isbn13, isbn_map)
            batch.append((
                "kaggle_goodreadsbooks", str(row["bookID"]), matched,
                row.get("title") or "Unknown title", row.get("authors"), isbn10, isbn13,
                None, None, row.get("language_code"), None, row.get("publication_date"),
                as_int(row.get("num_pages")), row.get("publisher"),
                as_float(row.get("average_rating")), as_int(row.get("ratings_count")),
            ))
            stats["rows"] += 1
            stats["matched"] += matched is not None
            if len(batch) >= METADATA_BATCH:
                insert_external_batch(conn, batch)
                batch.clear()
        insert_external_batch(conn, batch)
    return stats


def load_huggingface_metadata(conn, isbn_map):
    paths = sorted(DATA.glob("goodreads_books_clean_part-*.parquet"))
    if len(paths) != 2:
        raise FileNotFoundError("Expected both cleaned Hugging Face Parquet parts in data/.")
    stats, batch = Counter(), []
    columns = ["book_id", "title", "first_author", "description", "genres", "isbn10", "isbn13",
               "average_rating", "ratings_count", "language", "publication_date"]
    for path in paths:
        parquet = pq.ParquetFile(path)
        for record_batch in parquet.iter_batches(batch_size=METADATA_BATCH, columns=columns):
            for row in record_batch.to_pylist():
                isbn10, isbn13 = row.get("isbn10"), row.get("isbn13")
                matched = match_book(isbn10, isbn13, isbn_map)
                genres = row.get("genres") or []
                pub_date = row.get("publication_date")
                year = as_int(str(pub_date)[:4]) if pub_date else None
                batch.append((
                    "huggingface_pfaha", str(row.get("book_id") or ""), matched,
                    row.get("title") or "Unknown title", row.get("first_author"), isbn10, isbn13,
                    row.get("description"), json.dumps(genres, ensure_ascii=False), row.get("language"),
                    year, pub_date, None, None, as_float(row.get("average_rating")),
                    as_int(row.get("ratings_count")),
                ))
                stats["rows"] += 1
                stats["matched"] += matched is not None
                if len(batch) >= METADATA_BATCH:
                    insert_external_batch(conn, batch)
                    batch.clear()
        if batch:
            insert_external_batch(conn, batch)
            batch.clear()
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="SQLite database path")
    parser.add_argument("--rebuild", action="store_true", help="Delete and recreate only the selected project database")
    args = parser.parse_args()
    if args.rebuild and args.db.exists():
        args.db.unlink()
        for suffix in ("-wal", "-shm"):
            Path(str(args.db) + suffix).unlink(missing_ok=True)
    required = [PROCESSED / "goodbooks_clean.csv", PROCESSED / "goodreads2_clean.csv"]
    missing = [p for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Run python scripts/clean_datasets.py first; missing: " + ", ".join(map(str, missing)))

    conn = connect(args.db)
    print("Loading book metadata...", flush=True)
    book_count = load_books(conn)
    tag_count = load_tags(conn)
    print("Loading ratings and deterministic split...", flush=True)
    rating_stats = load_users_and_ratings(conn)
    isbn_map = build_isbn_map(conn)
    print("Loading Kaggle metadata...", flush=True)
    kaggle_stats = load_kaggle_metadata(conn, isbn_map)
    print("Loading Hugging Face metadata...", flush=True)
    hf_stats = load_huggingface_metadata(conn, isbn_map)
    conn.commit()

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "database": str(args.db),
        "split_seed": SEED,
        "rating_model_sample_percent": 3,
        "books_loaded": book_count,
        "users_loaded": conn.execute("SELECT COUNT(*) FROM users").fetchone()[0],
        "tags_loaded": tag_count,
        "ratings": dict(rating_stats),
        "kaggle_metadata": dict(kaggle_stats),
        "huggingface_metadata": dict(hf_stats),
        "book_tag_links_loaded": conn.execute("SELECT COUNT(*) FROM book_tags").fetchone()[0],
        "to_read_rows_loaded": conn.execute("SELECT COUNT(*) FROM to_read").fetchone()[0],
    }
    out = ROOT / "reports" / "database_load_summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    conn.close()


if __name__ == "__main__":
    main()
