-- SQLite schema for a normalized, reproducible book-recommendation workflow.
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS books (
    book_id INTEGER PRIMARY KEY,
    goodreads_book_id INTEGER UNIQUE,
    best_book_id INTEGER,
    work_id INTEGER,
    title TEXT NOT NULL,
    original_title TEXT,
    authors TEXT NOT NULL,
    publication_year INTEGER,
    language_code TEXT,
    isbn10 TEXT,
    isbn13 TEXT,
    average_rating REAL CHECK (average_rating IS NULL OR average_rating BETWEEN 0 AND 5),
    ratings_count INTEGER CHECK (ratings_count IS NULL OR ratings_count >= 0),
    books_count INTEGER CHECK (books_count IS NULL OR books_count >= 0),
    work_ratings_count INTEGER CHECK (work_ratings_count IS NULL OR work_ratings_count >= 0),
    work_text_reviews_count INTEGER CHECK (work_text_reviews_count IS NULL OR work_text_reviews_count >= 0)
);

CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY
);

CREATE TABLE IF NOT EXISTS ratings (
    user_id INTEGER NOT NULL REFERENCES users(user_id),
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    PRIMARY KEY (user_id, book_id)
);

-- A deterministic 80/20 split and small reproducible model sample are kept
-- separately from the original observed ratings.
CREATE TABLE IF NOT EXISTS rating_partitions (
    user_id INTEGER NOT NULL,
    book_id INTEGER NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('train', 'test')),
    model_sample INTEGER NOT NULL CHECK (model_sample IN (0, 1)),
    PRIMARY KEY (user_id, book_id),
    FOREIGN KEY (user_id, book_id) REFERENCES ratings(user_id, book_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS tags (
    tag_id INTEGER PRIMARY KEY,
    tag_name TEXT NOT NULL UNIQUE
);

-- The source project currently has tags.csv (tag names) but no book_tags.csv.
-- This relationship table is ready for the source association file if obtained.
CREATE TABLE IF NOT EXISTS book_tags (
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    tag_id INTEGER NOT NULL REFERENCES tags(tag_id),
    tag_count INTEGER CHECK (tag_count IS NULL OR tag_count >= 0),
    PRIMARY KEY (book_id, tag_id)
);

-- Optional reading-history input from the proposal; no to_read.csv is currently supplied.
CREATE TABLE IF NOT EXISTS to_read (
    user_id INTEGER NOT NULL REFERENCES users(user_id),
    book_id INTEGER NOT NULL REFERENCES books(book_id),
    PRIMARY KEY (user_id, book_id)
);

-- Catalog metadata from Kaggle and Hugging Face is retained with source identity.
-- ISBN joins are explicit and unmatched records remain available for audit.
CREATE TABLE IF NOT EXISTS external_book_metadata (
    source_name TEXT NOT NULL,
    source_record_id TEXT NOT NULL,
    matched_book_id INTEGER REFERENCES books(book_id),
    title TEXT NOT NULL,
    authors TEXT,
    isbn10 TEXT,
    isbn13 TEXT,
    description TEXT,
    genres_json TEXT,
    language_code TEXT,
    publication_year INTEGER,
    publication_date TEXT,
    page_count INTEGER CHECK (page_count IS NULL OR page_count >= 0),
    publisher TEXT,
    average_rating REAL CHECK (average_rating IS NULL OR average_rating BETWEEN 0 AND 5),
    ratings_count INTEGER CHECK (ratings_count IS NULL OR ratings_count >= 0),
    PRIMARY KEY (source_name, source_record_id)
);

CREATE TABLE IF NOT EXISTS model_evaluations (
    model_name TEXT NOT NULL,
    target_name TEXT NOT NULL,
    split_seed INTEGER NOT NULL,
    train_rows INTEGER NOT NULL,
    test_rows INTEGER NOT NULL,
    rmse REAL,
    mae REAL,
    r2 REAL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (model_name, target_name, split_seed)
);

CREATE INDEX IF NOT EXISTS idx_ratings_user ON ratings(user_id, book_id);
CREATE INDEX IF NOT EXISTS idx_ratings_book ON ratings(book_id, user_id);
CREATE INDEX IF NOT EXISTS idx_rating_partitions_split ON rating_partitions(split, model_sample, user_id);
CREATE INDEX IF NOT EXISTS idx_books_work_id ON books(work_id);
CREATE INDEX IF NOT EXISTS idx_books_isbn10 ON books(isbn10);
CREATE INDEX IF NOT EXISTS idx_books_isbn13 ON books(isbn13);
CREATE INDEX IF NOT EXISTS idx_external_metadata_isbn10 ON external_book_metadata(isbn10);
CREATE INDEX IF NOT EXISTS idx_external_metadata_isbn13 ON external_book_metadata(isbn13);
CREATE INDEX IF NOT EXISTS idx_external_metadata_match ON external_book_metadata(matched_book_id);
CREATE INDEX IF NOT EXISTS idx_book_tags_tag ON book_tags(tag_id, book_id);

-- One SQL view integrates the verified ISBN matches from both external catalogs.
-- Aggregate ratings are deliberately omitted from the model feature view to avoid
-- using a feature derived from the prediction target.
CREATE VIEW IF NOT EXISTS integrated_book_features AS
SELECT b.*,
       k.page_count AS kaggle_page_count,
       h.description AS hf_description,
       h.genres_json AS hf_genres_json,
       h.language_code AS hf_language_code,
       CASE WHEN k.matched_book_id IS NULL THEN 0 ELSE 1 END AS has_kaggle_metadata,
       CASE WHEN h.matched_book_id IS NULL THEN 0 ELSE 1 END AS has_huggingface_metadata
FROM books b
LEFT JOIN (
    SELECT matched_book_id, MAX(page_count) AS page_count
    FROM external_book_metadata
    WHERE source_name = 'kaggle_goodreadsbooks' AND matched_book_id IS NOT NULL
    GROUP BY matched_book_id
) k ON k.matched_book_id = b.book_id
LEFT JOIN (
    SELECT matched_book_id,
           MAX(description) AS description,
           MAX(genres_json) AS genres_json,
           MAX(language_code) AS language_code
    FROM external_book_metadata
    WHERE source_name = 'huggingface_pfaha' AND matched_book_id IS NOT NULL
    GROUP BY matched_book_id
) h ON h.matched_book_id = b.book_id;

CREATE VIEW IF NOT EXISTS book_rating_summary AS
SELECT b.book_id, b.title, COUNT(r.rating) AS interaction_count,
       AVG(r.rating) AS user_mean_rating,
       COUNT(DISTINCT r.user_id) AS distinct_raters
FROM books b LEFT JOIN ratings r ON r.book_id = b.book_id
GROUP BY b.book_id, b.title;

CREATE VIEW IF NOT EXISTS user_rating_summary AS
SELECT user_id, COUNT(*) AS rating_count, AVG(rating) AS mean_rating
FROM ratings GROUP BY user_id;
