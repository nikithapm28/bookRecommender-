# Goodreads Books Dataset Cleaning Report

Generated: 2026-12-05 04:07 UTC

## Source

- Dataset: [pfaha/goodreads-books](https://huggingface.co/datasets/pfaha/goodreads-books)
- Split: train
- Parquet shards processed: 100
- Output: two valid Parquet files in `data/goodreads_books_clean_part-*.parquet`; read both and concatenate rows to load the full cleaned catalog.
- The dataset card lists 500,000 train rows; the script records the downloaded count below for each run.

## Row counts

- Input rows: 500,000
- Rows missing title or first author removed: 160
- Rows participating in duplicate-key groups before reduction: 0
- Output rows: 499,840
- Rows removed overall: 160

## Cleaning rules applied

1. Kept only `book_id`, title, first author, description, genres, ISBN-10, ISBN-13, average rating, rating count, language, and publication date.
2. Trimmed title, author, description, language, and source ID; collapsed repeated whitespace; converted empty strings to null.
3. Normalized genres to a list, trimmed entries, removed blank entries, and removed case-insensitive duplicates while preserving order.
4. Removed ISBN punctuation and spaces, uppercased `X`, and retained only ISBNs with the expected length and valid checksum.
5. Parsed ratings and counts as numeric; invalid, negative counts and ratings outside 0–5 became null. Ratings became null when the count is zero or missing.
6. Parsed publication dates and stored valid dates as `YYYY-MM-DD`; invalid or missing dates became null.
7. Removed rows without both a title and first author.
8. Deduplicated by valid ISBN-13, otherwise valid ISBN-10, otherwise source book ID. For duplicates, kept the row with the most populated description/genres/ISBN/rating fields, then the higher rating count.
9. Wrote Parquet with Zstandard compression; source sample files remain unchanged.

## Output quality summary

- Missing descriptions: 65,557
- Missing valid ISBN-10: 28,795
- Missing valid ISBN-13: 30,257
- Missing average ratings: 148,378
- Rows with at least one genre: 192,356
- Output size: 152,998,257 bytes total

## Field changes

- `contributors` was simplified to the source `first_author` field for a consistent author feature.
- Detailed contributor records, series, format, pages, publisher, reviews count, work ID, URL, edition flags, and catalog flags were omitted because this project needs recommendation metadata and ISBN matching.
- Source catalog IDs and ISBNs are preserved as strings to avoid losing leading zeroes.
- Null values are preserved instead of being filled with guesses.
