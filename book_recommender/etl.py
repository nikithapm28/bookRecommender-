import csv
from pathlib import Path

from .db import get_connection

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"


def ensure_schema(db_path=None):
    conn = get_connection(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS books (
            book_id INTEGER PRIMARY KEY,
            title TEXT NOT NULL,
            author TEXT NOT NULL,
            genre TEXT,
            tags TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ratings (
            user_id INTEGER NOT NULL,
            book_id INTEGER NOT NULL,
            rating REAL NOT NULL,
            PRIMARY KEY (user_id, book_id)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS tags (
            book_id INTEGER NOT NULL,
            tag TEXT NOT NULL,
            PRIMARY KEY (book_id, tag)
        )
        """
    )
    conn.commit()
    conn.close()


def load_csv_file(csv_path, table_name, fieldnames):
    with open(csv_path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    if not rows:
        return

    conn = get_connection()
    placeholders = ", ".join(["?" for _ in fieldnames])
    columns = ", ".join(fieldnames)
    insert_sql = f"INSERT OR REPLACE INTO {table_name} ({columns}) VALUES ({placeholders})"
    for row in rows:
        values = tuple(row.get(field) for field in fieldnames)
        conn.execute(insert_sql, values)
    conn.commit()
    conn.close()


def seed_database(db_path=None):
    ensure_schema(db_path)
    conn = get_connection(db_path)
    if conn.execute("SELECT COUNT(*) FROM books").fetchone()[0] == 0:
        for table, file_name, columns in [
            ("books", "books.csv", ["book_id", "title", "author", "genre", "tags"]),
            ("ratings", "ratings.csv", ["user_id", "book_id", "rating"]),
            ("tags", "tags.csv", ["book_id", "tag"]),
        ]:
            csv_path = DATA_DIR / file_name
            with open(csv_path, newline="", encoding="utf-8") as file:
                reader = csv.DictReader(file)
                rows = list(reader)
            if not rows:
                continue
            placeholders = ", ".join(["?" for _ in columns])
            insert_sql = f"INSERT OR REPLACE INTO {table} ({', '.join(columns)}) VALUES ({placeholders})"
            conn.executemany(insert_sql, [tuple(row.get(field) for field in columns) for row in rows])
    conn.commit()
    conn.close()
