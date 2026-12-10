# BookRecommender: Comparing Rating Prediction and Book Ranking

**Team:** Nikitha Pandeshwar Manjunath and Nithilla Arunkumar

**Course:** CS 210 – Data Management in Data Science

**Working deadline:** December 10, 2026

> **Student revision required:** This is a working draft based on the current project files and outputs. The course guidelines say not to submit generated text directly. Both teammates should verify the results, add course-specific details, rewrite the text in their own words, and cite any tools they used.

## Abstract

This project examines how well simple machine-learning models predict book ratings and how well those predictions can rank books for recommendation. We built a Python and SQLite pipeline around Goodbooks-10k, then connected additional Goodreads metadata from Kaggle and Hugging Face when valid ISBNs matched. The cleaned database contains 10,000 books, 53,424 readers, and 5,976,479 user-book ratings. Linear Regression and Random Forest were trained to predict a reader's rating, using a deterministic train/test split and a fixed sample for practical runtime. Both models reduced rating prediction error compared with a global-mean baseline, with Linear Regression performing slightly better than Random Forest. However, when the models ranked unseen books, a most-rated-books baseline performed much better on NDCG@10, Precision@10, and Recall@10. The current evidence suggests that rating prediction alone does not produce a strong top-10 recommender, and the system needs a ranking-focused model and more useful item features. The database, cleaning scripts, SQL queries, and evaluation code make the experiment reproducible, while limited ISBN matching and missing tag associations restrict what can be concluded from the outside metadata.

## 1. Project question and motivation

Book catalogs contain more titles than a reader can reasonably browse. A recommendation system can shorten that search by using information about books and what readers liked. Our project question is: **How well do Linear Regression and Random Forest predict individual ratings, and do their predicted scores produce better top-10 book recommendations than a popularity baseline?**

This is relevant to data management because the inputs do not begin as one neat table. Ratings, core book details, and metadata from other catalogs arrive in different files and formats. The project therefore studies the pipeline as well as the models: how source data is cleaned, connected, stored in related tables, queried from Python, and evaluated with consistent data splits. We are not proposing a new recommendation algorithm. Our goal is a small, repeatable comparison on public book data.

The proposal described five recommendation approaches (popularity, item-based collaborative filtering, matrix factorization, TF-IDF content filtering, and a tuned hybrid) on PostgreSQL. The current implementation was narrowed to the user's updated model choices—Linear Regression and Random Forest—plus rating and popularity baselines, and uses SQLite. This is a scope change from the proposal. It allows the team to complete a model comparison and a database workflow, but it does not test all five of the original recommender methods.

## 2. Data sources and preparation

### 2.1 Sources and observations

The main interaction source is [Goodbooks-10k](https://github.com/zygmuntz/goodbooks-10k), which supplies ratings and book identifiers. Each observation in the ratings table is one reader's 1–5 star rating of one book. The current local rating file has **5,976,479 rows**, **53,424 distinct readers**, and **10,000 distinct books**. The rating is the prediction target; `user_id` and `book_id` identify the user-book pair. A book title is not the target variable.

Two extra sources provide book information. The [Kaggle Goodreads-books file](https://www.kaggle.com/datasets/jealousleopard/goodreadsbooks) contains **11,127 metadata rows**, including title, author, ISBN, language, pages, and review counts. The [pfaha Goodreads Books dataset on Hugging Face](https://huggingface.co/datasets/pfaha/goodreads-books) is a Parquet catalog; the cleaned project copy contains **499,840 rows** and keeps fields such as title, first author, description, genres, ISBNs, average rating, rating count, language, and publication date. Open Library appeared as an optional source in the proposal but is not part of the current pipeline.

The project joins external metadata to the Goodbooks book table only when a validated ISBN-10 or ISBN-13 matches exactly. The loader matched **1,628 Kaggle records** and **453 Hugging Face records** to Goodbooks. Other external rows remain in the database with a null matched book ID so they can be audited, but they are not forced into the recommendation catalog. This conservative matching avoids treating books with similar titles as the same book, but it means that much of the outside metadata cannot help the current models.

### 2.2 Cleaning steps and missing values

Raw source files are kept unchanged. `scripts/clean_datasets.py` writes cleaned Goodbooks and Kaggle CSVs into `data/processed/`; `scripts/clean_goodreads.py` writes the Hugging Face Parquet parts. The cleaning steps trim and normalize text, convert blank strings to null, parse numeric values and dates, check allowed ranges, validate ISBN checksums, remove rows missing required book identity fields, and resolve duplicate external records using a documented completeness rule. Four malformed Kaggle rows where an author name was split across fields are repaired by the cleaner.

The Goodbooks metadata export kept all 10,000 rows. It padded ISBN-10 values that had lost leading zeroes and reconstructed ISBN-13 where a valid ISBN-10 made that possible. Some ISBN values still fail validation or are missing; those are left null. The cleaned Kaggle file retained all 11,127 rows and recorded four invalid or missing ISBN-10 values and two missing publication dates. The Hugging Face cleaning retained 499,840 of 500,000 source rows after removing 160 rows without a title or first author. It recorded 65,557 missing descriptions, 28,795 missing valid ISBN-10 values, 30,257 missing valid ISBN-13 values, 148,378 missing average ratings, and 307,484 rows without a genre.

Missing values were not replaced with invented titles, ISBNs, descriptions, or genres. In the prediction models, missing numeric features are filled with training-set medians and missing categorical features with training-set most frequent values. These imputers are part of the scikit-learn pipelines and are fit on training rows only, which prevents information from the test set from shaping the imputation values. The full cleaning records are in `reports/data_cleaning_report.md` and `reports/goodreads_cleaning_report.md`.

### 2.3 Data quality, ethics, and limits

The rating table has no repeated `(user_id, book_id)` pair, and each rating must be an integer from 1 to 5. Database constraints also require each rating to reference an existing user and book. The rating source has no event timestamp in the project table, so this evaluation uses a random seeded split rather than a chronological test. Goodreads reader IDs are pseudonymous, but ratings and reading patterns still describe user behavior. The project does not attempt to identify people; it uses only IDs for grouping. Results may reflect Goodreads users and catalog coverage rather than all readers or all published books. Ratings may also be more likely to be submitted for books that readers feel strongly about.

The Goodbooks-10k repository includes a CC BY-SA 4.0 license. The Hugging Face dataset card currently labels its license as “other” and says users are responsible for following Goodreads terms; it describes the data as collected for research and educational purposes. The team should review that dataset card and Goodreads terms before submission or redistribution. The Kaggle file's current license should also be checked on its dataset page. The project report should not imply that “publicly available” automatically means unrestricted.

## 3. Exploratory analysis

The average rating across the core file is **3.92 out of 5**. The distribution is positive: four- and five-star ratings are much more common than one-star ratings. This supports reporting a mean-rating baseline and using four or five stars as the “relevant” label for top-10 ranking evaluation.

The counts per book show a long tail. A book in the middle of the catalog has 248 ratings, while the most-rated book has 22,806; the least-rated books in this file still have eight. A model that tends to recommend widely rated books may receive strong ranking results but provide little variety. We therefore report catalog coverage and recommendation popularity in addition to accuracy metrics.

Reader history also varies. The ranking evaluation sample has readers in the 20–99 and 100-or-more training-rating groups. The source includes readers with shorter histories, but the model-ranking experiment requires at least five training ratings and at least one held-out rating of four or five; therefore, the selected evaluation sample does not represent true new-reader cold start. These limits matter when interpreting the group results.

The EDA figures are in `reports/exploratory_analysis.md` and its `reports/figures/` folder. They show the rating distribution, books grouped by rating-count range, and readers grouped by history size. The model report adds RMSE and NDCG comparison figures. The data also shows a metadata integration gap: out of almost half a million cleaned Hugging Face records, only 453 join to the 10,000-book Goodbooks catalog through exact ISBNs. This suggests ISBN-based metadata expansion is currently limited by identifier coverage.

## 4. Database design and SQL workflow

The project uses SQLite, which is an allowed relational database in the course rubric. `sql/schema.sql` defines tables for books, users, ratings, train/test assignments, tags, book-tag associations, to-read items, external book metadata, and model evaluations. Foreign keys connect ratings to users and books, while a primary key prevents duplicate user-book ratings. Check constraints enforce the 1–5 rating range and nonnegative counts. Indexes support lookups by user, book, partition, ISBN, and metadata match.

The `integrated_book_features` view joins Goodbooks rows to external metadata that has an exact ISBN match. It deliberately omits outside aggregate ratings and counts from the model feature set, since these values are derived from reader ratings and could leak information about the target. Other views summarize ratings by book and by user. `sql/analysis_queries.sql` provides examples for dataset totals, rating distribution, popular books in the training set, reader-history groups, metadata matching, and tag links.

The Python loader in `scripts/load_database.py` imports cleaned sources, builds user records from ratings, creates a deterministic partition assignment, stores a small deterministic sample flag for model runtime, and records the ISBN match outcomes. It checks source rating validity and duplicate interactions while loading. The database is rebuilt locally at `data/recommender.sqlite`, which is ignored by Git because it is large; the included script recreates it. The model script reads features from SQL, trains models in Python, and writes evaluation metrics back into the `model_evaluations` table. This makes SQL part of the analysis workflow, rather than using CSV files in Pandas alone.

### 4.1 Reader dashboard

The Flask dashboard follows the pattern of a compact data application: a reader ID control, summary cards, recommendation lists, and an evaluation table. It connects to the same SQLite database and trained model files used by the analysis scripts. For the selected reader, it removes books already rated and shows the top ten books from the popularity baseline, Linear Regression, and Random Forest. The page also displays the overall held-out evaluation results so users can see that the regression models predict star ratings better than the mean while the popularity baseline ranks the current test sample better. The dashboard reports predicted ratings as estimates and labels the popularity score separately.

The tag dictionary currently contains 34,252 tag names, but the available project folder does not contain `book_tags.csv`, which maps those tag names to books. The `book_tags` table is prepared but has no associations. The `to_read` table is similarly ready, but no `to_read.csv` was available in the project folder. We did not generate fictional links. If the team obtains those source files, the loader can be expanded to populate these tables.

## 5. Methods and evaluation design

### 5.1 Rating prediction

The two requested prediction models are Linear Regression and Random Forest Regression. Linear Regression is a straightforward baseline that models a weighted additive relationship between the input features and the star rating. Random Forest combines many decision trees and can represent non-linear patterns and feature interactions. The input features include training-only user mean and count, training-only book mean and count, publication year, book count, page count where ISBN-matched metadata exists, description length, genre count, metadata match flags, author, and language fields.

The global-mean baseline predicts the mean training rating for every test observation. We report **RMSE** because it gives more weight to large prediction errors and **MAE** because it is easy to interpret as the average absolute star error. We also report **R-squared** as a measure of variance explained relative to predicting the mean. Model predictions are clipped to the valid 1–5 rating range before error metrics are computed.

### 5.2 Top-10 ranking

For each selected reader, candidate books are those not present in that reader's training history. Ratings of four or five in the held-out test data count as relevant books. Each model's predicted rating is used to order candidate books. The popularity baseline orders candidates by their number of training ratings, breaking ties by training mean rating.

We report **Precision@10**, the fraction of the top ten suggestions that were relevant; **Recall@10**, the fraction of that reader's held-out relevant books that appeared in the top ten; and **NDCG@10**, which gives more credit when relevant books appear earlier in the list. We also report **catalog coverage**, the share of the catalog recommended at least once, and the average number of training ratings for recommended books as a measure of popularity concentration. These extra measures show whether one method's ranking quality comes with a narrow set of already-popular books.

### 5.3 Split, sampling, and leakage controls

Every observed user-book rating receives a deterministic split assignment using seed 210, approximately 80% train and 20% test within each reader. There are 4,781,690 training interactions and 1,194,789 test interactions. The regression fitting and rating-error evaluation use a deterministic 3% interaction sample to keep local training practical: 143,895 training sample rows and 35,644 test sample rows. Training aggregates are calculated from all training interactions, not just the smaller regression sample. During feature construction, the rating being predicted is removed from the reader and book aggregates for training rows. For test rows, aggregates use training interactions only.

The ranking evaluation selects 100 readers from 53,338 readers who meet the minimum-history and held-out-liked-book criteria. Selection is reproducible with the same seed. The method is evaluated on the full catalog of unrated books for each selected reader. Source book-level average ratings and rating counts are not used as input features. Since the dataset does not provide a useful event timestamp, the split cannot reproduce a real future-time deployment. These results are a random holdout experiment, not a time-based simulation.

For a paired comparison, the script uses Wilcoxon signed-rank tests on each selected reader's NDCG@10 for each regressor against the popularity baseline. Holm adjustment is applied to the two model-versus-baseline p-values. Statistical significance does not tell whether an observed improvement is practically useful, so the reported average metric differences should also guide interpretation.

## 6. Results

### 6.1 Rating prediction results

| Model | RMSE ↓ | MAE ↓ | R-squared ↑ |
|---|---:|---:|---:|
| Global-mean baseline | 0.9950 | 0.7774 | 0.0000 |
| Linear Regression | 0.8615 | 0.6736 | 0.2503 |
| Random Forest | 0.8630 | 0.6744 | 0.2477 |

Both supervised models improve on the global mean for sampled rating prediction. Linear Regression has the best error in this run, but its advantage over Random Forest is small: the RMSE difference is 0.0015 and MAE differs by 0.0008. The R-squared values suggest that the feature set captures some rating variation, but much of a reader's rating behavior remains unexplained. This is not enough evidence to conclude that Linear Regression is generally the better model; repeated splits or a validation-based hyperparameter comparison would be needed for a more stable comparison.

### 6.2 Top-10 recommendation results

| Method | Readers | Precision@10 | Recall@10 | NDCG@10 | Catalog coverage | Avg. training ratings per recommended book |
|---|---:|---:|---:|---:|---:|---:|
| Popularity baseline | 100 | 0.0750 | 0.0494 | 0.0906 | 0.0030 | 13,523.6 |
| Linear Regression | 100 | 0.0010 | 0.0005 | 0.0022 | 0.0011 | 282.1 |
| Random Forest | 100 | 0.0070 | 0.0037 | 0.0142 | 0.0174 | 1,222.2 |

The rating regressors did not produce strong rankings. The popularity baseline had higher Precision@10, Recall@10, and NDCG@10 for this selected sample. Random Forest had higher catalog coverage than the other two methods, but its coverage was still 1.74% and its NDCG@10 remained far below the popularity score. Linear Regression recommended less popular titles on average, but this did not translate into more relevant recommendations. The results show why rating prediction metrics should not be treated as a substitute for ranking metrics.

The paired Wilcoxon tests found lower per-reader NDCG for both regressors than the popularity baseline in this sample. The Holm-adjusted p-values were approximately **9.10 × 10⁻¹⁰** for Linear Regression and **1.34 × 10⁻⁸** for Random Forest. The test is evidence about the sampled readers and this split; it does not establish that popularity is always best or that the difference will remain the same on other data.

### 6.3 History groups and limitations of the results

The 100 selected readers included 39 with at least 100 training ratings and 61 with 20–99. For the popularity baseline, NDCG@10 was 0.1359 in the 100-or-more group and 0.0616 in the 20–99 group. Linear Regression's NDCG@10 was 0.0000 and 0.0036 across those groups, and Random Forest's was 0.0250 and 0.0072. The small selected sample and lack of readers under 20 training ratings mean this is not a complete cold-start analysis. A larger evaluation sample and a separate new-reader or new-book setup would be needed.

The ranking results may also be affected by the fact that Goodbooks-10k contains books already selected for having many ratings. The popularity baseline is naturally well suited to this catalog. A useful next step would compare candidate ranking models that use reader-item similarity or learn directly from pairwise ranking examples. Adding valid book-tag associations could also make content-based features more informative. Such extensions are outside the current implemented experiment and should not be presented as completed work.

## 7. Progress, contribution, and changes from the proposal

The work completed includes cleaning scripts for the Goodbooks and Kaggle CSVs, a rerunnable Hugging Face metadata cleaner, a relational SQLite schema, a database loader, SQL analysis queries, EDA figures, model evaluation code, and generated reports. The current loader reports zero duplicate rating pairs, valid rating ranges, and a passing foreign-key check in the local database. The model output is saved to `reports/model_evaluation.json` and `reports/model_evaluation.md`, and the SQL database stores the rating metrics.

The proposal's database was PostgreSQL, and it planned authors and book-author link tables, tags and book-tags, to-read rows, recommendation outputs, and five recommendation methods. The implementation uses SQLite, with a simplified author field in the book record and a model-evaluation table. It includes a tags table but cannot populate book-tag links without the source mapping file. The planned five-method comparison was replaced by the two requested regressors, a global-mean rating baseline, and a popularity ranking baseline. This produced measurable preliminary results, but the original comparisons of item-based collaborative filtering, SVD, TF-IDF, and a tuned hybrid remain incomplete.

The proposal assigned Nikitha and Nithilla general tasks but did not specify detailed work logs. The team should confirm the contribution statement before submission. The working division recorded in project files is: Nikitha Pandeshwar Manjunath — database work and prediction models; Nithilla Arunkumar — data cleaning and prediction models. Both should review the full pipeline and participate in the required group video.

## 8. Risks, next steps, and conclusion

Current limitations include weak top-10 performance from the regressors, low ISBN match coverage, missing book-tag associations, the sampled regression evaluation, and ranking evaluation on 100 readers. The source files also need a final license review, especially the Kaggle record and the Hugging Face dataset card's “other” license label. These limits are documented rather than filled with guessed data or unsupported claims.

Before the December 10 deadline, the team should: (1) verify the source and output counts and rerun the pipeline from the README; (2) review every model metric and discuss why the ranking baseline wins; (3) rewrite and format this report to meet the 8–12 page group-of-two requirement; (4) add references and source acknowledgments, including any tools used; (5) confirm a contribution statement with both members; and (6) record a 5–8 minute video with both members explaining the problem, data, database, methods, results, conclusions, and contributions. If there is insufficient time for extra models, keep the current results, explain the scope change from the proposal, and do not claim the unfinished methods were implemented.

The preliminary results answer the narrower current question: the two regressors predict star ratings better than a global average on a small fixed test sample, but neither creates a better top-10 list than popularity on the current selected readers. The project demonstrates a Python and SQL data pipeline and a fair first comparison, while also identifying where the pipeline and recommendation approach need improvement.

## References and tools to verify

- Zygmunt Zając. [Goodbooks-10k GitHub repository and CC BY-SA 4.0 license](https://github.com/zygmuntz/goodbooks-10k).
- pfaha. [Goodreads Books dataset card](https://huggingface.co/datasets/pfaha/goodreads-books). The card describes scraped Goodreads metadata and displays the license label “other”; review its terms and Goodreads terms.
- JealousLeopard. [Goodreads-books dataset on Kaggle](https://www.kaggle.com/datasets/jealousleopard/goodreadsbooks). Verify the current data license shown on the page.
- scikit-learn documentation for [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html), [RandomForestRegressor](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html), and [metrics](https://scikit-learn.org/stable/modules/model_evaluation.html).
- SQLite documentation for [CREATE TABLE](https://www.sqlite.org/lang_createtable.html) and [foreign keys](https://www.sqlite.org/foreignkeys.html).
- Python libraries used by the pipeline include Pandas, NumPy, PyArrow, SciPy, scikit-learn, and SQLite (Python standard library). Add the exact versions from the project environment and cite any additional sources/tools the team used.
