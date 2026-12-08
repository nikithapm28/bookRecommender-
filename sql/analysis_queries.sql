-- 1. Overall rating coverage and scale.
SELECT COUNT(*) AS rating_rows,
       COUNT(DISTINCT user_id) AS users,
       COUNT(DISTINCT book_id) AS books,
       ROUND(AVG(rating), 3) AS mean_rating,
       MIN(rating) AS minimum_rating,
       MAX(rating) AS maximum_rating
FROM ratings;

-- 2. Rating distribution.
SELECT rating, COUNT(*) AS rating_count,
       ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM ratings), 2) AS percent
FROM ratings
GROUP BY rating
ORDER BY rating;

-- 3. Popularity baseline: most-rated titles, breaking ties by training mean.
SELECT b.book_id, b.title,
       COUNT(*) AS training_rating_count,
       ROUND(AVG(r.rating), 3) AS training_mean_rating
FROM ratings r
JOIN rating_partitions p USING (user_id, book_id)
JOIN books b USING (book_id)
WHERE p.split = 'train'
GROUP BY b.book_id, b.title
ORDER BY training_rating_count DESC, training_mean_rating DESC
LIMIT 10;

-- 4. Per-user history size for cold-start analysis.
SELECT CASE
         WHEN rating_count < 5 THEN 'fewer than 5'
         WHEN rating_count < 20 THEN '5-19'
         WHEN rating_count < 100 THEN '20-99'
         ELSE '100 or more'
       END AS history_group,
       COUNT(*) AS users
FROM user_rating_summary
GROUP BY history_group
ORDER BY MIN(rating_count);

-- 5. External metadata match rate by source.
SELECT source_name,
       COUNT(*) AS source_records,
       SUM(matched_book_id IS NOT NULL) AS matched_records,
       ROUND(100.0 * SUM(matched_book_id IS NOT NULL) / COUNT(*), 2) AS matched_percent
FROM external_book_metadata
GROUP BY source_name
ORDER BY source_name;

-- 6. Books with the fewest source fields populated (useful for quality review).
SELECT source_name,
       COUNT(*) AS records,
       SUM(isbn10 IS NULL) AS missing_isbn10,
       SUM(isbn13 IS NULL) AS missing_isbn13,
       SUM(average_rating IS NULL) AS missing_average_rating,
       SUM(genres_json IS NULL OR genres_json = '[]') AS missing_genres
FROM external_book_metadata
GROUP BY source_name
ORDER BY source_name;

-- 7. Tags can be connected after the team obtains book_tags.csv.
SELECT t.tag_name, COUNT(*) AS linked_books
FROM book_tags bt
JOIN tags t USING (tag_id)
GROUP BY t.tag_id, t.tag_name
ORDER BY linked_books DESC
LIMIT 20;
