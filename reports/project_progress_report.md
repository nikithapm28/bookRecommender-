# BookRecommender: Project Progress Update

**Updated:** December 8, 2026 · **Final deadline:** December 10, 2026

> This is a working draft. The course guidelines say generated text should not be submitted directly. Check the numbers and sources, then rewrite the report in the team's own words and cite tools and sources.

## 1. Project overview

Our project, BookRecommender, studies whether ratings and book information can help suggest books a reader may like. The team is Nikitha Pandeshwar Manjunath (database and prediction models) and Nithilla Arunkumar (data cleaning and prediction models). The main question has stayed the same since the proposal, but the implementation now focuses on Linear Regression and Random Forest because those models were requested for the current project.

## 2. Data

The project uses Goodbooks-10k ratings and book details, a Kaggle Goodreads metadata file, and the pfaha Goodreads catalog on Hugging Face; Open Library is not used. The core data has 10,000 books, 53,424 readers, and 5,976,479 ratings, with `rating` (1–5) as the target; title is an identifier/display field, not the target. Cleaning preserves missing metadata as null, repairs four malformed Kaggle author rows, validates numeric ranges and ISBN checksums, and reports missing fields; model imputers learn replacements from training data only. Exact ISBN matching connects 1,628 Kaggle rows and 453 Hugging Face rows to Goodbooks; the available files do not include `book_tags.csv` or `to_read.csv`, and Kaggle licensing should be checked by the team before submission.

## 3. Exploratory data analysis

The average rating is 3.92, and four- and five-star ratings are most common. Book rating counts are long-tailed: the median book has 248 ratings, compared with 22,806 for the most-rated book, so coverage and reader-history groups matter alongside average error. The cleaned Hugging Face catalog has 499,840 rows, but only 192,356 contain at least one genre, and the low exact ISBN match count limits use of that source in the combined model. The report now contains three EDA charts for rating distribution, ratings per book, and reader history, plus model comparison charts.

## 4. Methods

The updated models predict a reader's 1–5 `rating` using training-only reader/book rating summaries and available metadata; Linear Regression is a simple interpretable baseline model, while Random Forest can capture non-linear feature relationships. A global-mean rating baseline is used for rating prediction, and a most-rated-books baseline is used for top-10 recommendations. RMSE and MAE measure star-rating error, while Precision@10, Recall@10, NDCG@10, catalog coverage, and average popularity describe recommendation quality and variety. The deterministic split assigns about 80% of each user's ratings to training and 20% to test; the regression models use a fixed 3% sample for practical runtime, ranking metrics use 100 selected readers, aggregates use training rows only, and source aggregate ratings are excluded to reduce leakage.

## 5. Preliminary results

On 143,895 sampled training ratings and 35,644 sampled test ratings, Linear Regression reached RMSE 0.8615 and MAE 0.6736; Random Forest reached RMSE 0.8630 and MAE 0.6744. Both beat the global-mean baseline (RMSE 0.9950, MAE 0.7774) by a small margin over each other. For top-10 recommendations across 100 readers, the popularity baseline had NDCG@10 0.0906, compared with 0.0022 for Linear Regression and 0.0142 for Random Forest; popularity also had the highest recall, while Random Forest had the greatest catalog coverage among the three. This suggests the regressors can estimate ratings but need a better ranking strategy before they work well as recommenders; the paired Wilcoxon comparisons show lower per-reader NDCG for each regressor than the popularity baseline in this sample.

## 6. Progress against the plan

Python cleaning scripts, a reproducible SQLite loader, related SQL tables/views/queries, deterministic train/test assignments, model code, and generated EDA and evaluation reports are in place. The pipeline contains 5,976,479 ratings and preserves unmatched external metadata for review; FK checks and rating counts were checked after loading. Compared with the proposal, the database is SQLite rather than PostgreSQL and the five proposed recommendation strategies were narrowed to the requested regressors and two baselines; this is explained as a scope change, not as completion of the original five-model plan. The report, code, database setup instructions, and evaluation can be rerun, but the team still needs to review results, write its final report in its own words, and prepare the group video and contribution statement.

## 7. Challenges and risks

ISBN coverage is limited, so most outside catalog records cannot be joined to the 10,000 Goodbooks titles; exact matching avoids unsupported title-only joins. The proposal's tag links and to-read file were not available, which prevents tag-based analysis and means the tag tables are currently empty except for the tag dictionary. The Random Forests and Linear Regression rank less effectively than the popularity baseline in the current experiment, and the small fixed samples make the findings preliminary. The final deadline is December 10, so the main risk is time for writing, video recording, checking source licenses, and verifying that each teammate understands the work; if time is short, report the limitation clearly and prioritize required deliverables over extra model tuning.

## 8. Remaining plan through the deadline

**December 8:** Nikitha checks the SQLite schema/queries and model-evaluation outputs; Nithilla checks data-cleaning counts, missing-value handling, and metadata joins. Both teammates review the EDA and identify any incorrect claims. **December 9:** both members rewrite and fact-check the final report, document individual contributions and scope changes, and record the 5–8 minute video required for a two-person group. **December 10:** run the reproducibility steps on the available machine, review citations and submission files, and submit the report, code, source access notes, and database setup instructions. The current local database is ignored by Git because it is large; the provided loader recreates it from the included data files.
