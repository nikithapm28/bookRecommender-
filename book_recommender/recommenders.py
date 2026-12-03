import math
from collections import defaultdict

from .db import get_connection


def _pearson_similarity(user_a, user_b):
    common = set(user_a) & set(user_b)
    if len(common) < 2:
        return 0.0

    avg_a = sum(user_a[item] for item in common) / len(common)
    avg_b = sum(user_b[item] for item in common) / len(common)

    numerator = sum((user_a[item] - avg_a) * (user_b[item] - avg_b) for item in common)
    denominator_a = math.sqrt(sum((user_a[item] - avg_a) ** 2 for item in common))
    denominator_b = math.sqrt(sum((user_b[item] - avg_b) ** 2 for item in common))

    if denominator_a == 0 or denominator_b == 0:
        return 0.0

    return numerator / (denominator_a * denominator_b)


def get_user_ratings(user_id, db_path=None):
    conn = get_connection(db_path)
    rows = conn.execute(
        "SELECT book_id, rating FROM ratings WHERE user_id = ? ORDER BY book_id",
        (user_id,),
    ).fetchall()
    conn.close()
    return {int(row["book_id"]): float(row["rating"]) for row in rows}


def get_available_users(db_path=None):
    conn = get_connection(db_path)
    rows = conn.execute("SELECT DISTINCT user_id FROM ratings ORDER BY user_id").fetchall()
    conn.close()
    return [int(row["user_id"]) for row in rows]


def get_book_title(book_id, db_path=None):
    conn = get_connection(db_path)
    row = conn.execute("SELECT title FROM books WHERE book_id = ?", (book_id,)).fetchone()
    conn.close()
    return row["title"] if row else "Unknown Book"


def get_all_books(db_path=None):
    conn = get_connection(db_path)
    rows = conn.execute("SELECT book_id, title, author, genre, tags FROM books ORDER BY title").fetchall()
    conn.close()
    return [dict(row) for row in rows]


def collaborative_recommendations(user_id, limit=5, db_path=None):
    user_ratings = get_user_ratings(user_id, db_path)
    if not user_ratings:
        return []

    conn = get_connection(db_path)
    user_rows = conn.execute("SELECT DISTINCT user_id FROM ratings WHERE user_id != ? ORDER BY user_id", (user_id,)).fetchall()
    conn.close()

    weighted_scores = defaultdict(float)
    similarity_sum = defaultdict(float)

    for row in user_rows:
        other_user_id = int(row["user_id"])
        other_ratings = get_user_ratings(other_user_id, db_path)
        common = set(user_ratings) & set(other_ratings)
        if len(common) < 2:
            continue

        similarity = _pearson_similarity(user_ratings, other_ratings)
        if similarity <= 0:
            continue

        for book_id, rating in other_ratings.items():
            if book_id in user_ratings:
                continue
            weighted_scores[book_id] += similarity * rating
            similarity_sum[book_id] += abs(similarity)

    if not weighted_scores:
        return []

    results = []
    for book_id, score in weighted_scores.items():
        normalized = score / similarity_sum[book_id] if similarity_sum[book_id] else 0.0
        results.append({
            "book_id": int(book_id),
            "title": get_book_title(book_id, db_path),
            "score": round(normalized, 4),
        })

    return sorted(results, key=lambda item: item["score"], reverse=True)[:limit]


def content_based_recommendations(user_id, limit=5, db_path=None):
    user_ratings = get_user_ratings(user_id, db_path)
    if not user_ratings:
        return []

    conn = get_connection(db_path)
    rated_books = conn.execute(
        "SELECT b.book_id, b.title, b.author, b.genre, b.tags, COALESCE(t.tag, '') AS tag "
        "FROM books b LEFT JOIN tags t ON t.book_id = b.book_id "
        "WHERE b.book_id IN ({})".format(", ".join("?" for _ in user_ratings)),
        tuple(user_ratings.keys()),
    ).fetchall()

    user_profile = defaultdict(float)
    for row in rated_books:
        score = user_ratings[int(row["book_id"])]
        terms = [term.strip().lower() for term in (row["genre"], row["tags"], row["tag"]) if term]
        if row["genre"]:
            terms.extend(row["genre"].lower().split(","))
        if row["tags"]:
            terms.extend([tag.strip().lower() for tag in row["tags"].split(",")])
        if row["tag"]:
            terms.append(row["tag"].strip().lower())

        seen = set()
        for term in terms:
            if term not in seen:
                user_profile[term] += score
                seen.add(term)

    all_books = conn.execute("SELECT book_id, title, author, genre, tags FROM books ORDER BY book_id").fetchall()
    results = []
    for book in all_books:
        book_id = int(book["book_id"])
        if book_id in user_ratings:
            continue

        book_terms = []
        if book["genre"]:
            book_terms.extend([term.strip().lower() for term in book["genre"].split(",")])
        if book["tags"]:
            book_terms.extend([term.strip().lower() for term in book["tags"].split(",")])

        subquery = conn.execute(
            "SELECT tag FROM tags WHERE book_id = ? ORDER BY tag",
            (book_id,),
        ).fetchall()
        for row in subquery:
            book_terms.append(row["tag"].strip().lower())

        if not book_terms:
            continue

        score = 0.0
        seen = set()
        for term in book_terms:
            if term in user_profile and term not in seen:
                score += user_profile[term]
                seen.add(term)
        if score > 0:
            results.append({
                "book_id": book_id,
                "title": book["title"],
                "score": round(score, 4),
            })

    conn.close()
    return sorted(results, key=lambda item: item["score"], reverse=True)[:limit]


def hybrid_recommendations(user_id, limit=5, db_path=None):
    collab = collaborative_recommendations(user_id, limit=limit * 3, db_path=db_path)
    content = content_based_recommendations(user_id, limit=limit * 3, db_path=db_path)

    score_map = {}
    for entry in collab:
        score_map[entry["book_id"]] = {"collab": entry["score"], "content": 0.0}
    for entry in content:
        if entry["book_id"] in score_map:
            score_map[entry["book_id"]]["content"] = entry["score"]
        else:
            score_map[entry["book_id"]] = {"collab": 0.0, "content": entry["score"]}

    combined = []
    for book_id, values in score_map.items():
        collab_score = values["collab"]
        content_score = values["content"]
        hybrid_score = (collab_score + content_score) / 2
        combined.append({
            "book_id": int(book_id),
            "title": get_book_title(book_id, db_path),
            "score": round(hybrid_score, 4),
        })

    return sorted(combined, key=lambda item: item["score"], reverse=True)[:limit]


def get_dataset_summary(db_path=None):
    conn = get_connection(db_path)
    row = conn.execute(
        "SELECT COUNT(DISTINCT user_id) AS user_count, COUNT(DISTINCT book_id) AS book_count, COUNT(*) AS rating_count, AVG(rating) AS avg_rating FROM ratings"
    ).fetchone()
    conn.close()
    return {
        "user_count": int(row["user_count"]),
        "book_count": int(row["book_count"]),
        "rating_count": int(row["rating_count"]),
        "avg_rating": round(float(row["avg_rating"] or 0), 2),
    }


def get_cold_start_status(user_id, db_path=None):
    ratings = get_user_ratings(user_id, db_path)
    rating_count = len(ratings)
    if rating_count <= 2:
        return "cold-start"
    if rating_count <= 5:
        return "limited-history"
    return "normal"


def get_recommendation_summary(user_id, db_path=None):
    return {
        "user_id": user_id,
        "cold_start_status": get_cold_start_status(user_id, db_path),
        "dataset": get_dataset_summary(db_path),
        "collaborative": collaborative_recommendations(user_id, limit=5, db_path=db_path),
        "content_based": content_based_recommendations(user_id, limit=5, db_path=db_path),
        "hybrid": hybrid_recommendations(user_id, limit=5, db_path=db_path),
    }
