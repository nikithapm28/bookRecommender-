#!/usr/bin/env python3
"""Train and evaluate rating regressors and top-10 recommendations from SQLite."""

from __future__ import annotations

import argparse
import json
import math
import random
import sqlite3
import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import joblib
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DB_DEFAULT = ROOT / "data" / "recommender.sqlite"
SEED = 210
K = 10
NUMERIC = [
    "user_mean_train", "user_count_train", "book_mean_train", "book_count_train",
    "publication_year", "books_count", "kaggle_page_count", "description_chars",
    "genre_count", "has_kaggle_metadata", "has_huggingface_metadata",
]
CATEGORICAL = ["authors", "language_code", "hf_language_code"]
FEATURES = NUMERIC + CATEGORICAL


def connect(db_path):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def load_rating_sample(conn):
    query = """
    WITH user_train AS (
        SELECT r.user_id, SUM(r.rating) AS rating_sum, COUNT(*) AS rating_count
        FROM ratings r JOIN rating_partitions p USING (user_id, book_id)
        WHERE p.split = 'train' GROUP BY r.user_id
    ), book_train AS (
        SELECT r.book_id, SUM(r.rating) AS rating_sum, COUNT(*) AS rating_count
        FROM ratings r JOIN rating_partitions p USING (user_id, book_id)
        WHERE p.split = 'train' GROUP BY r.book_id
    )
    SELECT r.user_id, r.book_id, r.rating, p.split,
           CASE WHEN p.split = 'train' AND u.rating_count > 1
                THEN 1.0 * (u.rating_sum - r.rating) / (u.rating_count - 1)
                WHEN p.split = 'train' THEN NULL
                ELSE 1.0 * u.rating_sum / NULLIF(u.rating_count, 0) END AS user_mean_train,
           CASE WHEN p.split = 'train' THEN MAX(u.rating_count - 1, 0)
                ELSE COALESCE(u.rating_count, 0) END AS user_count_train,
           CASE WHEN p.split = 'train' AND bt.rating_count > 1
                THEN 1.0 * (bt.rating_sum - r.rating) / (bt.rating_count - 1)
                WHEN p.split = 'train' THEN NULL
                ELSE 1.0 * bt.rating_sum / NULLIF(bt.rating_count, 0) END AS book_mean_train,
           CASE WHEN p.split = 'train' THEN MAX(bt.rating_count - 1, 0)
                ELSE COALESCE(bt.rating_count, 0) END AS book_count_train,
           b.publication_year, b.books_count, b.kaggle_page_count,
           LENGTH(b.hf_description) AS description_chars,
           CASE WHEN b.hf_genres_json IS NULL OR b.hf_genres_json = '[]' THEN 0
                ELSE (LENGTH(b.hf_genres_json) - LENGTH(REPLACE(b.hf_genres_json, ',', '')) + 1) END AS genre_count,
           b.has_kaggle_metadata, b.has_huggingface_metadata,
           b.authors, b.language_code, b.hf_language_code
    FROM ratings r
    JOIN rating_partitions p USING (user_id, book_id)
    JOIN integrated_book_features b USING (book_id)
    LEFT JOIN user_train u USING (user_id)
    LEFT JOIN book_train bt USING (book_id)
    WHERE p.model_sample = 1
    """
    return pd.read_sql_query(query, conn)


def make_pipeline(model):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
    ])
    transform = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL),
    ], sparse_threshold=0.25)
    return Pipeline([("features", transform), ("model", model)])


def rating_prediction_metrics(y_true, y_pred):
    pred = pd.Series(y_pred).clip(1, 5).to_numpy()
    return {
        "rmse": round(math.sqrt(mean_squared_error(y_true, pred)), 4),
        "mae": round(mean_absolute_error(y_true, pred), 4),
        "r2": round(r2_score(y_true, pred), 4),
    }


def get_training_aggregates(conn):
    user_stats, book_stats = {}, {}
    for user_id, rating_sum, rating_count in conn.execute("""
        SELECT r.user_id, SUM(r.rating), COUNT(*)
        FROM ratings r JOIN rating_partitions p USING (user_id,book_id)
        WHERE p.split='train' GROUP BY r.user_id
    """):
        user_stats[user_id] = (rating_sum / rating_count, rating_count)
    for book_id, rating_sum, rating_count in conn.execute("""
        SELECT r.book_id, SUM(r.rating), COUNT(*)
        FROM ratings r JOIN rating_partitions p USING (user_id,book_id)
        WHERE p.split='train' GROUP BY r.book_id
    """):
        book_stats[book_id] = (rating_sum / rating_count, rating_count)
    catalog = pd.read_sql_query("""
        SELECT book_id, title, authors, language_code, publication_year, books_count,
               kaggle_page_count, hf_description, hf_genres_json, hf_language_code,
               has_kaggle_metadata, has_huggingface_metadata
        FROM integrated_book_features ORDER BY book_id
    """, conn)
    catalog["description_chars"] = catalog["hf_description"].fillna("").str.len()
    catalog["genre_count"] = catalog["hf_genres_json"].map(
        lambda value: 0 if not value or value == "[]" else value.count(",") + 1
    )
    catalog = catalog.set_index("book_id", drop=False)
    return user_stats, book_stats, catalog


def ranking_user_ids(conn, limit):
    ids = [row[0] for row in conn.execute("""
        SELECT r.user_id
        FROM ratings r JOIN rating_partitions p USING (user_id,book_id)
        GROUP BY r.user_id
        HAVING SUM(p.split='train') >= 5
           AND SUM(p.split='test' AND r.rating >= 4) >= 1
    """)]
    random.Random(SEED).shuffle(ids)
    return ids[:limit], len(ids)


def get_user_history(conn, user_id):
    train_books = {row[0] for row in conn.execute("""
        SELECT r.book_id FROM ratings r JOIN rating_partitions p USING (user_id,book_id)
        WHERE r.user_id=? AND p.split='train'
    """, (user_id,))}
    relevant = {row[0] for row in conn.execute("""
        SELECT r.book_id FROM ratings r JOIN rating_partitions p USING (user_id,book_id)
        WHERE r.user_id=? AND p.split='test' AND r.rating >= 4
    """, (user_id,))}
    train_count = conn.execute("SELECT COUNT(*) FROM rating_partitions WHERE user_id=? AND split='train'", (user_id,)).fetchone()[0]
    return train_books, relevant, train_count


def candidate_frame(catalog, user_id, user_stats, book_stats, global_mean, train_books):
    candidates = catalog.loc[~catalog.index.isin(train_books)].copy()
    user_mean, user_count = user_stats.get(user_id, (global_mean, 0))
    candidates["user_mean_train"] = user_mean
    candidates["user_count_train"] = user_count
    candidates["book_mean_train"] = [book_stats.get(bid, (global_mean, 0))[0] for bid in candidates.index]
    candidates["book_count_train"] = [book_stats.get(bid, (global_mean, 0))[1] for bid in candidates.index]
    return candidates


def topk_metrics(recommendations, relevant, book_stats, total_books):
    top = recommendations[:K]
    hits = [int(book_id in relevant) for book_id in top]
    precision = sum(hits) / K
    recall = sum(hits) / len(relevant) if relevant else 0.0
    dcg = sum(hit / math.log2(idx + 2) for idx, hit in enumerate(hits))
    ideal_n = min(K, len(relevant))
    idcg = sum(1 / math.log2(idx + 2) for idx in range(ideal_n))
    avg_popularity = statistics.mean([book_stats.get(book_id, (0, 0))[1] for book_id in top]) if top else 0.0
    return {
        "precision_at_10": precision,
        "recall_at_10": recall,
        "ndcg_at_10": dcg / idcg if idcg else 0.0,
        "recommended": top,
        "average_training_popularity": avg_popularity,
    }


def cold_start_group(count):
    if count < 5:
        return "fewer than 5"
    if count < 20:
        return "5-19"
    if count < 100:
        return "20-99"
    return "100 or more"


def evaluate_rankings(conn, models, user_stats, book_stats, catalog, global_mean, limit):
    users, eligible_total = ranking_user_ids(conn, limit)
    per_user, recommendations_by_model = defaultdict(list), defaultdict(list)
    for idx, user_id in enumerate(users, start=1):
        train_books, relevant, history_count = get_user_history(conn, user_id)
        if not relevant:
            continue
        candidates = candidate_frame(catalog, user_id, user_stats, book_stats, global_mean, train_books)
        if len(candidates) < K:
            continue
        popularity = sorted(candidates.index, key=lambda bid: (book_stats.get(bid, (0, 0))[1], book_stats.get(bid, (0, 0))[0]), reverse=True)
        predictions = {}
        X = candidates[FEATURES]
        for model_name, model in models.items():
            predictions[model_name] = model.predict(X)
        rankings = {"Popularity baseline": popularity}
        for model_name, scores in predictions.items():
            order = scores.argsort()[::-1]
            rankings[model_name] = candidates.index.to_numpy()[order].tolist()
        for method, ranking in rankings.items():
            metrics = topk_metrics(ranking, relevant, book_stats, len(catalog))
            metrics["user_id"] = user_id
            metrics["history_count"] = history_count
            metrics["history_group"] = cold_start_group(history_count)
            per_user[method].append(metrics)
            recommendations_by_model[method].append(metrics["recommended"])
        if idx % 20 == 0:
            print(f"Ranked {idx}/{len(users)} selected readers...", flush=True)

    results = {}
    for method, rows in per_user.items():
        results[method] = {
            metric: round(statistics.mean(row[metric] for row in rows), 5)
            for metric in ("precision_at_10", "recall_at_10", "ndcg_at_10", "average_training_popularity")
        }
        recommended_books = {bid for row in rows for bid in row["recommended"]}
        results[method]["catalog_coverage"] = round(len(recommended_books) / len(catalog), 5)
        results[method]["users_evaluated"] = len(rows)
        by_group = defaultdict(list)
        for row in rows:
            by_group[row["history_group"]].append(row)
        results[method]["by_history_group"] = {
            group: {
                "users": len(group_rows),
                "ndcg_at_10": round(statistics.mean(r["ndcg_at_10"] for r in group_rows), 5),
                "recall_at_10": round(statistics.mean(r["recall_at_10"] for r in group_rows), 5),
            }
            for group, group_rows in sorted(by_group.items())
        }
    results["evaluation_sample"] = {"eligible_users": eligible_total, "users_evaluated": len(users), "k": K}
    return results, per_user


def paired_tests(per_user):
    baseline = per_user.get("Popularity baseline", [])
    out = {}
    raw_p = []
    for model_name in ("Linear Regression", "Random Forest"):
        model_rows = per_user.get(model_name, [])
        common = {row["user_id"]: row for row in model_rows}
        base = {row["user_id"]: row for row in baseline}
        ids = sorted(set(common) & set(base))
        if len(ids) < 2:
            out[model_name] = {"test": "Wilcoxon signed-rank on per-reader NDCG@10", "users": len(ids), "p_value": None}
            continue
        try:
            p = float(wilcoxon(
                [common[i]["ndcg_at_10"] for i in ids],
                [base[i]["ndcg_at_10"] for i in ids],
                zero_method="pratt", alternative="two-sided",
            ).pvalue)
        except ValueError:  # All paired differences can be zero for a weak model.
            p = 1.0
        out[model_name] = {"test": "Wilcoxon signed-rank on per-reader NDCG@10", "users": len(ids), "p_value": p}
        raw_p.append((model_name, p))
    # Holm correction for the two planned model-vs-baseline comparisons.
    corrected = {}
    ordered = sorted(raw_p, key=lambda pair: pair[1])
    for i, (name, p) in enumerate(ordered):
        corrected[name] = min(1.0, p * (len(ordered) - i))
    for name, value in corrected.items():
        out[name]["holm_adjusted_p_value"] = value
    return out


def svg_bar_chart(path, title, labels, values, *, max_value=None, color="#3B73B9", value_format=".3f"):
    width, height = 850, 430
    left, right, top, bottom = 205, 35, 85, 55
    plot_width = width - left - right
    max_value = max_value or max(values) * 1.15
    row_height = (height - top - bottom) / max(len(values), 1)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width/2}" y="36" text-anchor="middle" font-family="Arial" font-size="22" font-weight="bold">{title}</text>',
    ]
    for i, (label, value) in enumerate(zip(labels, values)):
        y = top + i * row_height + row_height * 0.15
        bar_h = row_height * 0.62
        bar_w = max(2, min(plot_width, value / max_value * plot_width))
        parts.append(f'<text x="{left-12}" y="{y+bar_h*.72}" text-anchor="end" font-family="Arial" font-size="15">{label}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bar_w}" height="{bar_h}" rx="5" fill="{color}"/>')
        parts.append(f'<text x="{left+bar_w+8}" y="{y+bar_h*.72}" font-family="Arial" font-size="14">{format(value,value_format)}</text>')
    parts.append('</svg>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DB_DEFAULT)
    parser.add_argument("--ranking-users", type=int, default=100, help="Readers used for full-catalog top-10 evaluation")
    args = parser.parse_args()
    if not args.db.exists():
        raise FileNotFoundError(f"Database not found: {args.db}; run scripts/load_database.py first.")

    conn = connect(args.db)
    # Apply any newly added views/indexes in schema.sql without rebuilding the data.
    conn.executescript((ROOT / "sql" / "schema.sql").read_text(encoding="utf-8"))
    sample = load_rating_sample(conn)
    train = sample[sample["split"] == "train"].copy()
    test = sample[sample["split"] == "test"].copy()
    if train.empty or test.empty:
        raise RuntimeError("The deterministic rating sample must contain both train and test rows.")

    y_train, y_test = train["rating"].to_numpy(), test["rating"].to_numpy()
    train_X, test_X = train[FEATURES], test[FEATURES]
    global_mean = conn.execute("""
        SELECT AVG(r.rating) FROM ratings r JOIN rating_partitions p USING (user_id,book_id)
        WHERE p.split='train'
    """).fetchone()[0]
    results = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "target": "rating (individual user-book star rating, 1-5)",
        "split": {"rule": "deterministic hash split by user-book, approximately 80% train / 20% test", "seed": SEED},
        "model_sample": "3% deterministic sample of interactions from the full split; aggregate features use all training ratings",
        "features": FEATURES,
        "excluded_leaky_features": ["average_rating", "ratings_count", "work_ratings_count", "ratings_1 through ratings_5"],
        "train_rows": len(train),
        "test_rows": len(test),
        "baseline_global_mean": None,
        "rating_metrics": {},
    }
    baseline_pred = [global_mean] * len(y_test)
    results["baseline_global_mean"] = {"prediction": round(global_mean, 5), **rating_prediction_metrics(y_test, baseline_pred)}

    models = {
        "Linear Regression": make_pipeline(LinearRegression()),
        "Random Forest": make_pipeline(RandomForestRegressor(
            n_estimators=80, max_depth=16, min_samples_leaf=20, max_features=0.8,
            n_jobs=-1, random_state=SEED,
        )),
    }
    for name, model in models.items():
        print(f"Training {name} on {len(train):,} sampled training rows...", flush=True)
        model.fit(train_X, y_train)
        predictions = model.predict(test_X)
        results["rating_metrics"][name] = rating_prediction_metrics(y_test, predictions)

    model_artifact = ROOT / "models" / "rating_models.joblib"
    model_artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(models, model_artifact, compress=3)
    results["model_artifact"] = "models/rating_models.joblib"

    print("Scoring full book catalogs for top-10 evaluation...", flush=True)
    user_stats, book_stats, catalog = get_training_aggregates(conn)
    ranking_results, per_user = evaluate_rankings(conn, models, user_stats, book_stats, catalog, global_mean, args.ranking_users)
    results["top_10"] = ranking_results
    results["paired_tests"] = paired_tests(per_user)
    results["ranking_users_requested"] = args.ranking_users

    # Persist regression metrics so the SQL database is part of the analysis workflow.
    split_seed = SEED
    conn.executemany("""
        INSERT OR REPLACE INTO model_evaluations
        (model_name,target_name,split_seed,train_rows,test_rows,rmse,mae,r2)
        VALUES (?,?,?,?,?,?,?,?)
    """, [
        ("Global mean baseline", "rating", split_seed, len(train), len(test),
         results["baseline_global_mean"]["rmse"], results["baseline_global_mean"]["mae"], results["baseline_global_mean"]["r2"]),
        *[(name, "rating", split_seed, len(train), len(test), metrics["rmse"], metrics["mae"], metrics["r2"])
          for name, metrics in results["rating_metrics"].items()],
    ])
    conn.commit()
    conn.close()

    report_json = ROOT / "reports" / "model_evaluation.json"
    report_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    figure_dir = ROOT / "reports" / "figures"
    rating_labels = ["Global mean baseline", *results["rating_metrics"].keys()]
    rating_rmse = [results["baseline_global_mean"]["rmse"], *[m["rmse"] for m in results["rating_metrics"].values()]]
    top_names = [name for name in ranking_results if name != "evaluation_sample"]
    top_ndcg = [ranking_results[name]["ndcg_at_10"] for name in top_names]
    svg_bar_chart(figure_dir / "rating_rmse.svg", "Rating prediction error (lower is better)", rating_labels, rating_rmse, color="#3B73B9")
    svg_bar_chart(figure_dir / "recommendation_ndcg10.svg", "Top-10 ranking quality (higher is better)", top_names, top_ndcg, color="#2C8C68", value_format=".4f")

    md = [
        "# Model Evaluation Results", "", f"Generated: {results['generated_at']}", "",
        "## Setup", "",
        f"- Target: `{results['target']}`.",
        f"- Split: {results['split']['rule']} (seed {SEED}).",
        f"- Models train on {len(train):,} sampled training interactions and are scored on {len(test):,} sampled test interactions; train-only user/book rating aggregates use all training rows.",
        "- Missing numeric values are imputed with training medians and categorical values with training modes inside each model pipeline.",
        "- Aggregate book ratings and rating-count columns are excluded from model features because they are derived from ratings and could leak target information.",
        "", "## Rating prediction", "",
        "| Model | RMSE (lower is better) | MAE (lower is better) | R-squared |",
        "|---|---:|---:|---:|",
        f"| Global mean baseline | {results['baseline_global_mean']['rmse']:.4f} | {results['baseline_global_mean']['mae']:.4f} | {results['baseline_global_mean']['r2']:.4f} |",
    ]
    for name, m in results["rating_metrics"].items():
        md.append(f"| {name} | {m['rmse']:.4f} | {m['mae']:.4f} | {m['r2']:.4f} |")
    md += [
        "", f"![RMSE comparison](figures/rating_rmse.svg)", "",
        "## Top-10 recommendation evaluation", "",
        "Ranking metrics use the full catalog of books not rated in each selected reader's training history; held-out ratings of 4 or 5 are relevant.",
        "| Method | Readers | Precision@10 | Recall@10 | NDCG@10 | Catalog coverage | Average training popularity |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in top_names:
        m = ranking_results[name]
        md.append(f"| {name} | {m['users_evaluated']} | {m['precision_at_10']:.4f} | {m['recall_at_10']:.4f} | {m['ndcg_at_10']:.4f} | {m['catalog_coverage']:.4f} | {m['average_training_popularity']:.1f} |")
    md += ["", "![NDCG at 10 comparison](figures/recommendation_ndcg10.svg)", "", "### Cold-start groups", ""]
    for method in top_names:
        m = ranking_results[method]
        md.append(f"**{method}**")
        for group, values in m["by_history_group"].items():
            md.append(f"- {group}: {values['users']} readers, Recall@10 {values['recall_at_10']:.4f}, NDCG@10 {values['ndcg_at_10']:.4f}.")
        md.append("")
    md += ["### Paired comparison", "", "Wilcoxon signed-rank tests compare each regressor with the popularity baseline using per-reader NDCG@10; Holm-adjusted p-values are included where enough readers were evaluated.", ""]
    for name, test in results["paired_tests"].items():
        md.append(f"- {name}: {test.get('users', 0)} readers, p={test.get('p_value')}, Holm-adjusted p={test.get('holm_adjusted_p_value')}.")
    md += ["", "## Interpretation notes", "", "Interpret the model results as a reproducible project comparison, not proof that a model is best for all readers. The rating-regression test sample is a small deterministic subset of the full 5.98-million-row dataset so both Linear Regression and Random Forest can run locally; ranking metrics are averaged over the selected readers listed above. Check the JSON file for exact sample counts and history-group metrics."]
    (ROOT / "reports" / "model_evaluation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote model results to {report_json} and reports/model_evaluation.md")


if __name__ == "__main__":
    main()
