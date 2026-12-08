#!/usr/bin/env python3
"""Clean the Goodbooks and Kaggle CSV sources without overwriting raw files."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "processed"

GOODBOOKS_FIELDS = [
    "book_id", "goodreads_book_id", "best_book_id", "work_id", "books_count",
    "isbn", "isbn13", "authors", "original_publication_year", "original_title",
    "title", "language_code", "average_rating", "ratings_count", "work_ratings_count",
    "work_text_reviews_count", "ratings_1", "ratings_2", "ratings_3", "ratings_4", "ratings_5",
]
KAGGLE_FIELDS = [
    "bookID", "title", "authors", "average_rating", "isbn", "isbn13", "language_code",
    "num_pages", "ratings_count", "text_reviews_count", "publication_date", "publisher",
]


def text(value):
    if value is None:
        return None
    value = re.sub(r"\s+", " ", str(value)).strip()
    return value or None


def number(value, *, integer=False, minimum=None, maximum=None):
    value = text(value)
    if value is None:
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(result) or (minimum is not None and result < minimum) or (maximum is not None and result > maximum):
        return None
    if integer:
        if not result.is_integer():
            return None
        return int(result)
    return result


def isbn_text(value):
    value = text(value)
    if value is None:
        return None
    if re.fullmatch(r"\d+\.0+", value):
        value = value.split(".", 1)[0]
    try:
        # Some source rows encode ISBN-13 as scientific notation. Decimal avoids
        # introducing another float rounding step while expanding that notation.
        if "e" in value.lower():
            value = format(Decimal(value), "f").split(".", 1)[0]
    except InvalidOperation:
        return None
    return re.sub(r"[^0-9Xx]", "", value).upper()


def clean_isbn10(value):
    value = isbn_text(value)
    if value and len(value) == 9 and value.isdigit():
        value = value.zfill(10)
    if not value or len(value) != 10:
        return None
    try:
        values = [10 if ch == "X" else int(ch) for ch in value]
    except ValueError:
        return None
    if sum((10 - i) * n for i, n in enumerate(values)) % 11:
        return None
    return value


def clean_isbn13(value):
    value = isbn_text(value)
    if not value or len(value) != 13 or not value.isdigit():
        return None
    nums = [int(ch) for ch in value]
    if sum(n * (1 if i % 2 == 0 else 3) for i, n in enumerate(nums)) % 10:
        return None
    return value


def isbn13_from_isbn10(isbn10):
    if not isbn10:
        return None
    first12 = "978" + isbn10[:9]
    total = sum(int(ch) * (1 if i % 2 == 0 else 3) for i, ch in enumerate(first12))
    check = (10 - total % 10) % 10
    return first12 + str(check)


def clean_year(value):
    value = number(value, integer=True, minimum=-3000, maximum=datetime.now().year + 1)
    return value


def clean_date(value):
    value = text(value)
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%d-%b-%Y"):
        try:
            return datetime.strptime(value[:10], fmt).date().isoformat()
        except ValueError:
            pass
    return None


def counts(rows, fields):
    return {field: sum(not text(row.get(field)) for row in rows) for field in fields}


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def clean_goodbooks():
    source = DATA / "goodbooks.csv"
    if not source.exists():
        raise FileNotFoundError(f"Missing input: {source}")
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        raw = [{(k or "").strip(): v for k, v in row.items()} for row in reader]

    raw_nulls = counts(raw, GOODBOOKS_FIELDS)
    output, seen, dropped_required, isbn13_rebuilt, isbn10_padded = [], set(), 0, 0, 0
    for row in raw:
        source_isbn10 = isbn_text(row.get("isbn"))
        if source_isbn10 and len(source_isbn10) == 9 and source_isbn10.isdigit():
            isbn10_padded += 1
        valid_isbn10 = clean_isbn10(row.get("isbn"))
        valid_isbn13 = clean_isbn13(row.get("isbn13"))
        if not valid_isbn13 and valid_isbn10:
            valid_isbn13 = isbn13_from_isbn10(valid_isbn10)
            isbn13_rebuilt += 1
        cleaned = {
            "book_id": number(row.get("book_id"), integer=True, minimum=1),
            "goodreads_book_id": number(row.get("goodreads_book_id"), integer=True, minimum=1),
            "best_book_id": number(row.get("best_book_id"), integer=True, minimum=1),
            "work_id": number(row.get("work_id"), integer=True, minimum=1),
            "books_count": number(row.get("books_count"), integer=True, minimum=0),
            "isbn": valid_isbn10,
            "isbn13": valid_isbn13,
            "authors": text(row.get("authors")),
            "original_publication_year": clean_year(row.get("original_publication_year")),
            "original_title": text(row.get("original_title")),
            "title": text(row.get("title")),
            "language_code": text(row.get("language_code")),
            "average_rating": number(row.get("average_rating"), minimum=0, maximum=5),
            "ratings_count": number(row.get("ratings_count"), integer=True, minimum=0),
            "work_ratings_count": number(row.get("work_ratings_count"), integer=True, minimum=0),
            "work_text_reviews_count": number(row.get("work_text_reviews_count"), integer=True, minimum=0),
        }
        for col in ("ratings_1", "ratings_2", "ratings_3", "ratings_4", "ratings_5"):
            cleaned[col] = number(row.get(col), integer=True, minimum=0)
        if cleaned["book_id"] is None or not cleaned["title"] or not cleaned["authors"]:
            dropped_required += 1
            continue
        if cleaned["book_id"] in seen:
            continue
        seen.add(cleaned["book_id"])
        output.append(cleaned)

    out_fields = GOODBOOKS_FIELDS
    after_nulls = counts(output, out_fields)
    return output, {
        "source": source.name, "input_rows": len(raw), "output_rows": len(output),
        "dropped_missing_id_title_author": dropped_required,
        "duplicate_book_ids_removed": len(raw) - dropped_required - len(output),
        "isbn10_zero_padded": isbn10_padded,
        "isbn13_rebuilt_from_valid_isbn10": isbn13_rebuilt,
        "missing_before": raw_nulls, "missing_after": after_nulls,
        "removed_columns": ["image_url", "small_image_url"],
    }


def clean_kaggle():
    source = DATA / "goodreads2.csv"
    if not source.exists():
        raise FileNotFoundError(f"Missing input: {source}")
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        source_header = [(h or "").strip() for h in next(reader)]
        raw_rows, repaired = [], 0
        for row in reader:
            if len(row) == len(source_header) + 1 and "authors" in source_header:
                author_idx = source_header.index("authors")
                row = row[:author_idx] + [row[author_idx] + "," + row[author_idx + 1]] + row[author_idx + 2:]
                repaired += 1
            if len(row) != len(source_header):
                continue
            raw_rows.append({key: val for key, val in zip(source_header, row)})

    raw_nulls = counts(raw_rows, source_header)
    output, seen = [], set()
    dropped_required = 0
    for row in raw_rows:
        record_id = number(row.get("bookID"), integer=True, minimum=1)
        title, authors = text(row.get("title")), text(row.get("authors"))
        if record_id is None or not title or not authors:
            dropped_required += 1
            continue
        if record_id in seen:
            continue
        seen.add(record_id)
        pages_key = "num_pages" if "num_pages" in row else "  num_pages"
        valid_isbn10 = clean_isbn10(row.get("isbn"))
        valid_isbn13 = clean_isbn13(row.get("isbn13"))
        if not valid_isbn13 and valid_isbn10:
            valid_isbn13 = isbn13_from_isbn10(valid_isbn10)
        output.append({
            "bookID": record_id,
            "title": title,
            "authors": authors,
            "average_rating": number(row.get("average_rating"), minimum=0, maximum=5),
            "isbn": valid_isbn10,
            "isbn13": valid_isbn13,
            "language_code": text(row.get("language_code")),
            "num_pages": number(row.get(pages_key), integer=True, minimum=0),
            "ratings_count": number(row.get("ratings_count"), integer=True, minimum=0),
            "text_reviews_count": number(row.get("text_reviews_count"), integer=True, minimum=0),
            "publication_date": clean_date(row.get("publication_date")),
            "publisher": text(row.get("publisher")),
        })
    after_nulls = counts(output, KAGGLE_FIELDS)
    return output, {
        "source": source.name, "input_rows": len(raw_rows), "output_rows": len(output),
        "malformed_author_rows_repaired": repaired,
        "dropped_missing_id_title_author": dropped_required,
        "duplicate_book_ids_removed": len(raw_rows) - dropped_required - len(output),
        "missing_before": raw_nulls, "missing_after": after_nulls,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    goodbooks, g_stats = clean_goodbooks()
    kaggle, k_stats = clean_kaggle()
    write_csv(OUT / "goodbooks_clean.csv", GOODBOOKS_FIELDS, goodbooks)
    write_csv(OUT / "goodreads2_clean.csv", KAGGLE_FIELDS, kaggle)
    report = {
        "generated_on": datetime.now().date().isoformat(),
        "cleaning_policies": [
            "Raw source files are preserved; cleaned CSVs are written to data/processed/.",
            "Whitespace is trimmed and repeated whitespace is collapsed; blank text becomes SQL/Pandas null-compatible empty output.",
            "ISBNs are stored as strings, scientific notation is expanded with Decimal, and invalid ISBN checksums become null.",
            "Invalid numeric values and out-of-range average ratings become null; negative counts are rejected as null.",
            "Rows without a source ID, title, or author are removed; duplicate source IDs keep the first source row.",
            "Missing values are not replaced with invented sentinel values. Model imputers are fitted on training data only.",
            "Goodbooks image URL columns are omitted from the cleaned file; source ratings are validated during database import.",
        ],
        "goodbooks": g_stats,
        "kaggle_goodreadsbooks": k_stats,
    }
    (OUT / "cleaning_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = [
        "# Data Cleaning Report", "", f"Generated: {report['generated_on']}", "",
        "## Rules", "", *[f"- {rule}" for rule in report["cleaning_policies"]], "",
    ]
    for title, key in [("Goodbooks-10k metadata", "goodbooks"), ("Kaggle Goodreads metadata", "kaggle_goodreadsbooks")]:
        stats = report[key]
        lines += [f"## {title}", "", f"- Input rows: {stats['input_rows']:,}", f"- Output rows: {stats['output_rows']:,}"]
        for field, count in stats.items():
            if field not in {"input_rows", "output_rows", "missing_before", "missing_after", "source"}:
                value = ", ".join(count) if isinstance(count, list) else f"{count:,}"
                lines.append(f"- {field.replace('_', ' ').capitalize()}: {value}")
        lines += ["", "### Missing values before -> after", "", "| Field | Before | After |", "|---|---:|---:|"]
        all_fields = sorted(set(stats["missing_before"]) | set(stats["missing_after"]))
        for field in all_fields:
            before, after = stats["missing_before"].get(field, 0), stats["missing_after"].get(field, 0)
            lines.append(f"| `{field}` | {before:,} | {after:,} |")
        lines.append("")
    (ROOT / "reports" / "data_cleaning_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(goodbooks):,} Goodbooks rows and {len(kaggle):,} Kaggle rows to {OUT}")
    print(f"Cleaning report: {ROOT / 'reports' / 'data_cleaning_report.md'}")


if __name__ == "__main__":
    main()
