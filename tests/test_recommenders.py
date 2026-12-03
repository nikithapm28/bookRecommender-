from pathlib import Path

from book_recommender.etl import seed_database
from book_recommender.recommenders import get_recommendation_summary


def test_recommendation_summary_for_user(tmp_path):
    db_path = tmp_path / "test_books.db"
    seed_database(db_path=db_path)

    result = get_recommendation_summary(1, db_path=db_path)

    assert result["user_id"] == 1
    assert isinstance(result["collaborative"], list)
    assert isinstance(result["content_based"], list)
    assert isinstance(result["hybrid"], list)
    assert all(len(items) <= 5 for items in result.values() if isinstance(items, list))
