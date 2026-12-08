# Data Cleaning Report

Generated: 2026-12-08

## Rules

- Raw source files are preserved; cleaned CSVs are written to data/processed/.
- Whitespace is trimmed and repeated whitespace is collapsed; blank text becomes SQL/Pandas null-compatible empty output.
- ISBNs are stored as strings, scientific notation is expanded with Decimal, and invalid ISBN checksums become null.
- Invalid numeric values and out-of-range average ratings become null; negative counts are rejected as null.
- Rows without a source ID, title, or author are removed; duplicate source IDs keep the first source row.
- Missing values are not replaced with invented sentinel values. Model imputers are fitted on training data only.
- Goodbooks image URL columns are omitted from the cleaned file; source ratings are validated during database import.

## Goodbooks-10k metadata

- Input rows: 10,000
- Output rows: 10,000
- Dropped missing id title author: 0
- Duplicate book ids removed: 0
- Isbn10 zero padded: 5,573
- Isbn13 rebuilt from valid isbn10: 7,415
- Removed columns: image_url, small_image_url

### Missing values before -> after

| Field | Before | After |
|---|---:|---:|
| `authors` | 0 | 0 |
| `average_rating` | 0 | 0 |
| `best_book_id` | 0 | 0 |
| `book_id` | 0 | 0 |
| `books_count` | 0 | 0 |
| `goodreads_book_id` | 0 | 0 |
| `isbn` | 700 | 1,747 |
| `isbn13` | 585 | 1,628 |
| `language_code` | 1,084 | 1,084 |
| `original_publication_year` | 21 | 21 |
| `original_title` | 590 | 590 |
| `ratings_1` | 0 | 0 |
| `ratings_2` | 0 | 0 |
| `ratings_3` | 0 | 0 |
| `ratings_4` | 0 | 0 |
| `ratings_5` | 0 | 0 |
| `ratings_count` | 0 | 0 |
| `title` | 0 | 0 |
| `work_id` | 0 | 0 |
| `work_ratings_count` | 0 | 0 |
| `work_text_reviews_count` | 0 | 0 |

## Kaggle Goodreads metadata

- Input rows: 11,127
- Output rows: 11,127
- Malformed author rows repaired: 4
- Dropped missing id title author: 0
- Duplicate book ids removed: 0

### Missing values before -> after

| Field | Before | After |
|---|---:|---:|
| `authors` | 0 | 0 |
| `average_rating` | 0 | 0 |
| `bookID` | 0 | 0 |
| `isbn` | 0 | 4 |
| `isbn13` | 0 | 0 |
| `language_code` | 0 | 0 |
| `num_pages` | 0 | 0 |
| `publication_date` | 0 | 2 |
| `publisher` | 0 | 0 |
| `ratings_count` | 0 | 0 |
| `text_reviews_count` | 0 | 0 |
| `title` | 0 | 0 |
