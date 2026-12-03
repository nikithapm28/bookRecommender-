import os
from pathlib import Path
import sqlite3

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "books.db"


def get_database_url():
    return os.getenv("DATABASE_URL") or os.getenv("POSTGRES_URL") or str(DEFAULT_DB_PATH)


def get_connection(db_path=None):
    if db_path is None:
        db_path = get_database_url()

    if str(db_path).startswith("postgresql://") or str(db_path).startswith("postgres://"):
        try:
            import psycopg2
        except ImportError as exc:
            raise RuntimeError("PostgreSQL support requires psycopg2-binary to be installed.") from exc
        return psycopg2.connect(str(db_path))

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn
