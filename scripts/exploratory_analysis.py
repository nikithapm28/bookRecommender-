#!/usr/bin/env python3
"""Create small, reproducible EDA tables and SVG figures from the SQLite database."""

from __future__ import annotations

import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "recommender.sqlite"
FIGURES = ROOT / "reports" / "figures"


def bar_chart(path: Path, title: str, rows: list[tuple[str, float]], *, max_value=None):
    width, height = 820, max(280, 100 + 48 * len(rows))
    left, right, top = 210, 80, 65
    plot_width = width - left - right
    max_value = max_value or max((value for _, value in rows), default=1) * 1.1
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="34" text-anchor="middle" font-family="Arial" font-size="20" font-weight="bold">{title}</text>',
    ]
    for i, (label, value) in enumerate(rows):
        y = top + i * 45
        bar_w = max(2, plot_width * value / max_value)
        parts.append(f'<text x="{left-10}" y="{y+20}" text-anchor="end" font-family="Arial" font-size="14">{label}</text>')
        parts.append(f'<rect x="{left}" y="{y}" width="{bar_w:.1f}" height="25" rx="3" fill="#3B73B9"/>')
        parts.append(f'<text x="{left+bar_w+8:.1f}" y="{y+18}" font-family="Arial" font-size="13">{value:,.0f}</text>')
    parts.append('</svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def main():
    if not DB.exists():
        raise FileNotFoundError("Run scripts/load_database.py first.")
    FIGURES.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB) as conn:
        rating_distribution = conn.execute("SELECT rating, COUNT(*) FROM ratings GROUP BY rating ORDER BY rating").fetchall()
        per_book = [row[0] for row in conn.execute("SELECT COUNT(*) FROM ratings GROUP BY book_id")]
        user_groups = conn.execute("""
            SELECT CASE WHEN rating_count < 5 THEN 'Under 5'
                        WHEN rating_count < 20 THEN '5 to 19'
                        WHEN rating_count < 100 THEN '20 to 99'
                        ELSE '100 or more' END AS bucket, COUNT(*)
            FROM user_rating_summary GROUP BY bucket
            ORDER BY CASE bucket WHEN 'Under 5' THEN 1 WHEN '5 to 19' THEN 2 WHEN '20 to 99' THEN 3 ELSE 4 END
        """).fetchall()
        metadata_matches = conn.execute("""
            SELECT source_name, COUNT(*), SUM(matched_book_id IS NOT NULL)
            FROM external_book_metadata GROUP BY source_name ORDER BY source_name
        """).fetchall()
        summary = conn.execute("""
            SELECT COUNT(*), COUNT(DISTINCT user_id), COUNT(DISTINCT book_id), AVG(rating)
            FROM ratings
        """).fetchone()
    ratings = [(f"{star} star", count) for star, count in rating_distribution]
    bar_chart(FIGURES / "eda_rating_distribution.svg", "Goodbooks rating distribution", ratings)
    # Rating counts are strongly skewed, so log10 bins make the long tail readable.
    bins = [("1 to 9", 0), ("10 to 99", 0), ("100 to 999", 0), ("1,000 to 9,999", 0), ("10,000+", 0)]
    bounds = [10, 100, 1_000, 10_000]
    counts = [0] * 5
    for count in per_book:
        index = next((i for i, edge in enumerate(bounds) if count < edge), 4)
        counts[index] += 1
    bar_chart(FIGURES / "eda_book_rating_counts.svg", "Books by number of ratings", [(label, counts[i]) for i, (label, _) in enumerate(bins)])
    bar_chart(FIGURES / "eda_user_history.svg", "Users by rating history size", [(str(label), count) for label, count in user_groups])

    report = [
        "# Exploratory Data Analysis", "",
        f"The core ratings table has **{summary[0]:,} ratings**, **{summary[1]:,} users**, and **{summary[2]:,} books**. The overall mean rating is **{summary[3]:.2f} out of 5**.", "",
        "## Rating distribution", "", "![Rating distribution](figures/eda_rating_distribution.svg)", "",
        "Ratings are concentrated at four and five stars. This positive skew makes a global mean rating a useful baseline and means ranking metrics should focus on held-out ratings of four or five.", "",
        "## Rating history concentration", "", "![Ratings per book](figures/eda_book_rating_counts.svg)", "",
        f"Books have a median of **{sorted(per_book)[len(per_book)//2]:,}** ratings (minimum {min(per_book):,}; maximum {max(per_book):,}). The long tail motivates reporting performance by history size as well as an overall average.", "",
        "## Reader history", "", "![Reader rating history groups](figures/eda_user_history.svg)", "",
        "Readers contribute very different amounts of feedback, so a single score can hide cold-start behavior. The fixed 80/20 split is applied within each reader's observed ratings.", "",
        "## Additional metadata integration", "", "| Source | Records | Exact ISBN matches to Goodbooks |", "|---|---:|---:|",
    ]
    report.extend(f"| {source} | {total:,} | {matched:,} |" for source, total, matched in metadata_matches)
    report += ["", "ISBN matching is exact after validation; unmatched catalog records are retained in SQL for auditing and are not forced into the Goodbooks catalog. The proposal's book-to-tag mapping and to-read file were not present, so those links are not analyzed.", ""]
    (ROOT / "reports" / "exploratory_analysis.md").write_text("\n".join(report), encoding="utf-8")
    print("Wrote reports/exploratory_analysis.md and three EDA figures.")


if __name__ == "__main__":
    main()
