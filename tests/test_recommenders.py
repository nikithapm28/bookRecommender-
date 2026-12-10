import sqlite3

from book_recommender.app import create_app
from book_recommender.recommenders import get_recommendation_summary


def test_recommendation_summary_for_user(tmp_path):
    db_path = tmp_path / "test_books.db"
    with sqlite3.connect(db_path) as conn:
        conn.executescript("""
            CREATE TABLE books (book_id INTEGER PRIMARY KEY, title TEXT, author TEXT, genre TEXT, tags TEXT);
            CREATE TABLE ratings (user_id INTEGER, book_id INTEGER, rating REAL, PRIMARY KEY(user_id, book_id));
            CREATE TABLE tags (book_id INTEGER, tag TEXT, PRIMARY KEY(book_id, tag));
            INSERT INTO books VALUES
                (1, 'Book One', 'Author A', 'fantasy', 'magic'),
                (2, 'Book Two', 'Author B', 'mystery', 'detective'),
                (3, 'Book Three', 'Author A', 'fantasy', 'magic'),
                (4, 'Book Four', 'Author C', 'history', 'war'),
                (5, 'Book Five', 'Author D', 'fantasy', 'quest');
            INSERT INTO ratings VALUES
                (1, 1, 5), (1, 2, 4),
                (2, 1, 5), (2, 2, 4), (2, 3, 5),
                (3, 1, 4), (3, 2, 5), (3, 4, 4);
            INSERT INTO tags VALUES (1, 'magic'), (3, 'magic'), (5, 'quest');
        """)

    result = get_recommendation_summary(1, db_path=str(db_path))

    assert result["user_id"] == 1
    assert isinstance(result["collaborative"], list)
    assert isinstance(result["content_based"], list)
    assert isinstance(result["hybrid"], list)
    assert all(len(items) <= 5 for items in result.values() if isinstance(items, list))


def test_dashboard_routes_without_project_data(tmp_path):
    app = create_app(
        db_path=tmp_path / "missing.sqlite",
        model_path=tmp_path / "missing.joblib",
        results_path=tmp_path / "missing.json",
    )
    client = app.test_client()

    assert client.get("/").status_code == 200
    health = client.get("/health").get_json()
    assert health == {"status": "ok", "database": False, "models": False}
    invalid_reader = client.get("/api/dashboard?user_id=0")
    assert invalid_reader.status_code == 400
