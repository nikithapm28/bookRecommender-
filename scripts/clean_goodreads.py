#!/usr/bin/env python3
"""Download and clean pfaha/goodreads-books into a compact project dataset."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUTS = [DATA_DIR / f"goodreads_books_clean_part-{part:03d}.parquet" for part in (1, 2)]
REPORT = ROOT / "reports" / "goodreads_cleaning_report.md"
API = "https://datasets-server.huggingface.co/parquet?dataset=pfaha/goodreads-books"
KEEP = [
    "book_id", "title", "first_author", "description", "genres", "isbn10",
    "isbn13", "average_rating", "ratings_count", "language", "publication_date",
]


def clean_text(value):
    if value is None or pd.isna(value):
        return None
    value = re.sub(r"\s+", " ", str(value)).strip()
    return value or None


def clean_isbn(value, length):
    if value is None or pd.isna(value):
        return None
    value = re.sub(r"[^0-9Xx]", "", str(value)).upper()
    if length == 10 and len(value) == 10:
        nums = [10 if c == "X" else int(c) for c in value]
        return value if sum((10 - i) * n for i, n in enumerate(nums)) % 11 == 0 else None
    if length == 13 and len(value) == 13 and value.isdigit():
        nums = [int(c) for c in value]
        return value if sum(n * (1 if i % 2 == 0 else 3) for i, n in enumerate(nums)) % 10 == 0 else None
    return None


def clean_genres(value):
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except (ValueError, TypeError):
            value = [value]
    # PyArrow commonly exposes list columns as NumPy arrays in pandas.
    if not isinstance(value, (list, tuple, set)):
        try:
            value = list(value)
        except TypeError:
            return []
    result, seen = [], set()
    for item in value:
        item = clean_text(item)
        if item:
            key = item.casefold()
            if key not in seen:
                result.append(item)
                seen.add(key)
    return result


def get_source_shards():
    response = requests.get(API, timeout=60)
    response.raise_for_status()
    payload = response.json()
    return payload["parquet_files"]


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    shards = get_source_shards()
    raw_parts = []
    for i, shard in enumerate(shards, 1):
        print(f"Downloading shard {i}/{len(shards)} ({shard['filename']})", flush=True)
        response = requests.get(shard["url"], timeout=180)
        response.raise_for_status()
        from io import BytesIO
        raw_parts.append(pd.read_parquet(BytesIO(response.content)))
    raw = pd.concat(raw_parts, ignore_index=True)
    input_rows = len(raw)

    # Retain only fields used for catalog content, ISBN matching, and rating features.
    missing_columns = [column for column in KEEP if column not in raw.columns]
    if missing_columns:
        raise ValueError(f"Source schema is missing expected fields: {missing_columns}")
    df = raw[KEEP].copy()
    df["title"] = df["title"].map(clean_text)
    df["first_author"] = df["first_author"].map(clean_text)
    df["description"] = df["description"].map(clean_text)
    df["language"] = df["language"].map(clean_text)
    df["book_id"] = df["book_id"].map(clean_text)
    df["isbn10"] = df["isbn10"].map(lambda x: clean_isbn(x, 10))
    df["isbn13"] = df["isbn13"].map(lambda x: clean_isbn(x, 13))
    df["genres"] = df["genres"].map(clean_genres)
    for field in ("average_rating", "ratings_count"):
        df[field] = pd.to_numeric(df[field], errors="coerce")
    df["ratings_count"] = df["ratings_count"].where(df["ratings_count"] >= 0)
    df["ratings_count"] = df["ratings_count"].round().astype("Int64")
    df["average_rating"] = df["average_rating"].where(df["average_rating"].between(0, 5))
    df["average_rating"] = df["average_rating"].where(df["ratings_count"].fillna(0) > 0)
    parsed_date = pd.to_datetime(df["publication_date"], errors="coerce", utc=True)
    df["publication_date"] = parsed_date.dt.strftime("%Y-%m-%d")
    df.loc[parsed_date.isna(), "publication_date"] = None

    before_required = len(df)
    df = df[df["title"].notna() & df["first_author"].notna()].copy()
    dropped_required = before_required - len(df)

    # Prefer ISBN-13, then ISBN-10, then the source book ID as the record identity.
    df["_identity"] = df["isbn13"].map(lambda x: f"13:{x}" if x else None)
    df["_identity"] = df["_identity"].fillna(df["isbn10"].map(lambda x: f"10:{x}" if x else None))
    df["_identity"] = df["_identity"].fillna(df["book_id"].map(lambda x: f"id:{x}" if x else None))
    df["_completeness"] = df["description"].notna().astype(int) + df["genres"].map(bool).astype(int)
    df["_completeness"] += df["isbn13"].notna().astype(int) + df["isbn10"].notna().astype(int)
    df["_completeness"] += df["average_rating"].notna().astype(int)
    duplicate_rows = int(df.duplicated("_identity", keep=False).sum())
    df = df.sort_values(["_completeness", "ratings_count"], ascending=[False, False], na_position="last")
    df = df.drop_duplicates("_identity", keep="first")
    df = df.drop(columns=["_identity", "_completeness"])
    df = df.reset_index(drop=True)
    chunk_size = (len(df) + len(OUTPUTS) - 1) // len(OUTPUTS)
    for index, output_path in enumerate(OUTPUTS):
        chunk = df.iloc[index * chunk_size : (index + 1) * chunk_size]
        if len(chunk):
            chunk.to_parquet(output_path, index=False, compression="zstd")

    report = [
        "# Goodreads Books Dataset Cleaning Report", "",
        f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "", "## Source", "",
        "- Dataset: [pfaha/goodreads-books](https://huggingface.co/datasets/pfaha/goodreads-books)",
        "- Split: train", f"- Parquet shards processed: {len(shards)}",
        "- Output: two valid Parquet files in `data/goodreads_books_clean_part-*.parquet`; read both and concatenate rows to load the full cleaned catalog.",
        "- The dataset card lists 500,000 train rows; the script records the downloaded count below for each run.",
        "", "## Row counts", "",
        f"- Input rows: {input_rows:,}", f"- Rows missing title or first author removed: {dropped_required:,}",
        f"- Rows participating in duplicate-key groups before reduction: {duplicate_rows:,}",
        f"- Output rows: {len(df):,}", f"- Rows removed overall: {input_rows - len(df):,}",
        "", "## Cleaning rules applied", "",
        "1. Kept only `book_id`, title, first author, description, genres, ISBN-10, ISBN-13, average rating, rating count, language, and publication date.",
        "2. Trimmed title, author, description, language, and source ID; collapsed repeated whitespace; converted empty strings to null.",
        "3. Normalized genres to a list, trimmed entries, removed blank entries, and removed case-insensitive duplicates while preserving order.",
        "4. Removed ISBN punctuation and spaces, uppercased `X`, and retained only ISBNs with the expected length and valid checksum.",
        "5. Parsed ratings and counts as numeric; invalid, negative counts and ratings outside 0–5 became null. Ratings became null when the count is zero or missing.",
        "6. Parsed publication dates and stored valid dates as `YYYY-MM-DD`; invalid or missing dates became null.",
        "7. Removed rows without both a title and first author.",
        "8. Deduplicated by valid ISBN-13, otherwise valid ISBN-10, otherwise source book ID. For duplicates, kept the row with the most populated description/genres/ISBN/rating fields, then the higher rating count.",
        "9. Wrote Parquet with Zstandard compression; source sample files remain unchanged.",
        "", "## Output quality summary", "",
        f"- Missing descriptions: {int(df['description'].isna().sum()):,}",
        f"- Missing valid ISBN-10: {int(df['isbn10'].isna().sum()):,}",
        f"- Missing valid ISBN-13: {int(df['isbn13'].isna().sum()):,}",
        f"- Missing average ratings: {int(df['average_rating'].isna().sum()):,}",
        f"- Rows with at least one genre: {int(df['genres'].map(bool).sum()):,}",
        f"- Output size: {sum(path.stat().st_size for path in OUTPUTS if path.exists()):,} bytes total",
        "", "## Field changes", "",
        "- `contributors` was simplified to the source `first_author` field for a consistent author feature.",
        "- Detailed contributor records, series, format, pages, publisher, reviews count, work ID, URL, edition flags, and catalog flags were omitted because this project needs recommendation metadata and ISBN matching.",
        "- Source catalog IDs and ISBNs are preserved as strings to avoid losing leading zeroes.",
        "- Null values are preserved instead of being filled with guesses.",
    ]
    REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"Wrote {len(OUTPUTS)} Parquet parts ({sum(path.stat().st_size for path in OUTPUTS):,} bytes total) and {REPORT}")


if __name__ == "__main__":
    main()
