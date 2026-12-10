"""Flask dashboard backed by the project's SQLite database and trained models."""

from __future__ import annotations

import json
import os
import sqlite3
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

from scripts.train_models import FEATURES, candidate_frame, get_training_aggregates

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data" / "recommender.sqlite"
DEFAULT_MODELS = ROOT / "models" / "rating_models.joblib"
DEFAULT_RESULTS = ROOT / "reports" / "model_evaluation.json"


def connect(db_path: str):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@lru_cache(maxsize=2)
def load_runtime(db_path: str, model_path: str):
    if not Path(db_path).exists():
        raise FileNotFoundError("The project database is missing. Build it with scripts/load_database.py.")
    if not Path(model_path).exists():
        raise FileNotFoundError("Trained model files are missing. Run scripts/train_models.py first.")
    conn = connect(db_path)
    user_stats, book_stats, catalog = get_training_aggregates(conn)
    global_mean = conn.execute("""
        SELECT AVG(r.rating) FROM ratings r
        JOIN rating_partitions p USING (user_id, book_id)
        WHERE p.split='train'
    """).fetchone()[0]
    conn.close()
    return joblib.load(model_path), user_stats, book_stats, catalog, float(global_mean)


def _book_payload(book_id, catalog, book_stats, score, *, score_label):
    row = catalog.loc[book_id]
    training_mean, training_count = book_stats.get(book_id, (0.0, 0))
    year = row.get("publication_year")
    title = row.get("title")
    author = row.get("authors")
    if pd.isna(title):
        title = "Untitled"
    if pd.isna(author):
        author = "Author not listed"
    if pd.isna(year):
        year = None
    return {
        "book_id": int(book_id),
        "title": str(title),
        "author": str(author),
        "year": int(year) if year is not None and str(year) != "nan" else None,
        "score": round(float(score), 2),
        "score_label": score_label,
        "average_training_rating": round(float(training_mean), 2),
        "training_rating_count": int(training_count),
    }


def build_dashboard(db_path: str, model_path: str, results_path: str, user_id: int):
    models, user_stats, book_stats, catalog, global_mean = load_runtime(db_path, model_path)
    conn = connect(db_path)
    user_row = conn.execute("""
        SELECT COUNT(*) AS rating_count, AVG(rating) AS average_rating
        FROM ratings WHERE user_id=?
    """, (user_id,)).fetchone()
    if not user_row or user_row["rating_count"] == 0:
        conn.close()
        raise LookupError(f"Reader {user_id} does not have a rating history in this dataset.")
    train_books = {row[0] for row in conn.execute(
        "SELECT book_id FROM rating_partitions WHERE user_id=? AND split='train'", (user_id,)
    )}
    all_rated = {row[0] for row in conn.execute(
        "SELECT book_id FROM ratings WHERE user_id=?", (user_id,)
    )}
    conn.close()

    candidates = candidate_frame(catalog, user_id, user_stats, book_stats, global_mean, train_books)
    candidates = candidates.loc[~candidates.index.isin(all_rated)]
    candidates = candidates.loc[candidates["title"].notna()]

    if candidates.empty:
        recommendations = {"Popularity baseline": [], "Linear Regression": [], "Random Forest": []}
    else:
        popular_ids = sorted(
            candidates.index,
            key=lambda bid: (book_stats.get(int(bid), (global_mean, 0))[1],
                             book_stats.get(int(bid), (global_mean, 0))[0]),
            reverse=True,
        )[:10]
        recommendations = {
            "Popularity baseline": [
                _book_payload(bid, catalog, book_stats,
                              book_stats.get(int(bid), (global_mean, 0))[0],
                              score_label="Training average")
                for bid in popular_ids
            ]
        }
        X = candidates[FEATURES]
        for name in ("Linear Regression", "Random Forest"):
            predictions = models[name].predict(X).clip(1, 5)
            order = predictions.argsort()[::-1][:10]
            recommendations[name] = [
                _book_payload(candidates.index[int(i)], catalog, book_stats, predictions[int(i)],
                              score_label="Predicted rating")
                for i in order
            ]

    try:
        results = json.loads(Path(results_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        results = {}
    top_metrics = results.get("top_10", {})
    return {
        "reader": {
            "id": user_id,
            "ratings": int(user_row["rating_count"]),
            "average_rating": round(float(user_row["average_rating"] or 0), 2),
        },
        "recommendations": recommendations,
        "rating_metrics": results.get("rating_metrics", {}),
        "baseline_global_mean": results.get("baseline_global_mean", {}),
        "ranking_metrics": {
            name: values for name, values in top_metrics.items() if name != "evaluation_sample"
        },
        "evaluation_sample": top_metrics.get("evaluation_sample", {}),
        "generated_at": results.get("generated_at"),
    }


def create_app(db_path=None, model_path=None, results_path=None):
    app = Flask(__name__, template_folder=str(ROOT / "templates"), static_folder=str(ROOT / "static"))
    app.config.update(
        BOOK_DB=str(db_path or os.environ.get("BOOKRECOMMENDER_DB", DEFAULT_DB)),
        MODEL_FILE=str(model_path or os.environ.get("BOOKRECOMMENDER_MODELS", DEFAULT_MODELS)),
        RESULTS_FILE=str(results_path or os.environ.get("BOOKRECOMMENDER_RESULTS", DEFAULT_RESULTS)),
    )

    @app.get("/")
    def index():
        summary = None
        if Path(app.config["BOOK_DB"]).exists():
            conn = connect(app.config["BOOK_DB"])
            summary = conn.execute("""
                SELECT COUNT(DISTINCT user_id) AS users,
                       COUNT(DISTINCT book_id) AS books,
                       COUNT(*) AS ratings,
                       AVG(rating) AS average_rating
                FROM ratings
            """).fetchone()
            summary = dict(summary)
            summary["average_rating"] = round(float(summary["average_rating"] or 0), 2)
            conn.close()
        return render_template("index.html", summary=summary)

    @app.get("/api/dashboard")
    def dashboard():
        raw_user_id = request.args.get("user_id", "1")
        try:
            user_id = int(raw_user_id)
            if user_id < 1:
                raise ValueError
        except ValueError:
            return jsonify({"error": "Enter a positive whole-number reader ID."}), 400
        try:
            data = build_dashboard(
                app.config["BOOK_DB"], app.config["MODEL_FILE"],
                app.config["RESULTS_FILE"], user_id,
            )
        except FileNotFoundError as exc:
            return jsonify({"error": str(exc)}), 503
        except LookupError as exc:
            return jsonify({"error": str(exc)}), 404
        return jsonify(data)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "database": Path(app.config["BOOK_DB"]).exists(),
                        "models": Path(app.config["MODEL_FILE"]).exists()})

    return app


app = create_app()
